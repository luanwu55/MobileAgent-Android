
package com.mobileagent.app.agent

import android.graphics.Bitmap
import android.util.Log
import com.mobileagent.app.api.ApiConfig
import com.mobileagent.app.api.VlmApiClient
import com.mobileagent.app.controller.DeviceController
import com.mobileagent.app.util.CoordinateConverter
import com.mobileagent.app.util.JsonActionParser
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.cancel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class StepResult(
    val step: Int,
    val phase: String,
    val message: String,
    val promptSnippet: String = "",
    val response: String = "",
    val durationMs: Long = 0,
    val imageCount: Int = 0
)

class AgentLoop(
    private val controller: DeviceController,
    private val apiClient: VlmApiClient,
    private val config: ApiConfig
) {
    private val manager = Manager()
    private val executor = Executor()
    private val reflector = ActionReflector()
    private val notetaker = Notetaker()

    private val _stepResults =
        MutableSharedFlow<StepResult>(extraBufferCapacity = 100)

    val stepResults: SharedFlow<StepResult> = _stepResults

    private val jobLock = Any()

    @Volatile
    private var job: Job? = null

    fun start(instruction: String, scope: CoroutineScope) {
        synchronized(jobLock) {
            if (job?.isActive == true) {
                Log.w(TAG, "Agent loop is already running")
                return
            }

            val newJob = scope.launch(start = CoroutineStart.LAZY) {
                val thisJob = currentCoroutineContext()[Job]

                try {
                    runLoop(instruction)
                } catch (e: CancellationException) {
                    Log.i(TAG, "Agent loop cancelled")
                    throw e
                } catch (e: Exception) {
                    Log.e(TAG, "Agent loop failed", e)

                    emit(
                        StepResult(
                            step = -1,
                            phase = "error",
                            message = "Agent loop error: ${e.message}"
                        )
                    )
                } finally {
                    synchronized(jobLock) {
                        if (job === thisJob) {
                            job = null
                        }
                    }
                }
            }

            job = newJob
            newJob.start()
        }
    }

    /**
     * Requests cancellation.
     * The completion callback runs only after the loop has actually ended.
     */
    fun stop(onComplete: (() -> Unit)? = null) {
        val runningJob = synchronized(jobLock) {
            job
        }

        if (runningJob == null) {
            onComplete?.invoke()
            return
        }

        runningJob.cancel()

        if (onComplete != null) {
            runningJob.invokeOnCompletion {
                synchronized(jobLock) {
                    if (job === runningJob) {
                        job = null
                    }
                }
                onComplete()
            }
        } else {
            runningJob.invokeOnCompletion {
                synchronized(jobLock) {
                    if (job === runningJob) {
                        job = null
                    }
                }
            }
        }
    }

    /**
     * Cancels the loop and waits for it to fully finish.
     *
     * NonCancellable is important here:
     * service cleanup must not continue to native engine release
     * before the synchronous native prediction call has returned.
     */
    suspend fun stopAndJoin() {
        withContext(NonCancellable) {
            val runningJob = synchronized(jobLock) {
                job
            } ?: return@withContext

            runningJob.cancel()
            runningJob.join()

            synchronized(jobLock) {
                if (job === runningJob) {
                    job = null
                }
            }
        }
    }

    val isRunning: Boolean
        get() = synchronized(jobLock) {
            job?.isActive == true
        }

    private suspend fun callApi(
        step: Int,
        phase: String,
        prompt: String,
        images: List<Bitmap>
    ): String? {
        currentCoroutineContext().ensureActive()

        emit(
            StepResult(
                step = step,
                phase = phase,
                message = "Calling API…",
                promptSnippet = prompt.takeLast(300),
                imageCount = images.size
            )
        )

        val startTime = System.currentTimeMillis()

        val result = apiClient.predictWithImages(
            null,
            prompt,
            images
        )

        val duration = System.currentTimeMillis() - startTime

        // Native inference is synchronous and may not respond to cancellation.
        // Check cancellation immediately after it returns.
        currentCoroutineContext().ensureActive()

        if (result.isFailure) {
            val errorMessage =
                result.exceptionOrNull()?.message ?: "Unknown API error"

            emit(
                StepResult(
                    step = step,
                    phase = phase,
                    message = "API FAILED: $errorMessage",
                    promptSnippet = prompt.takeLast(200),
                    durationMs = duration,
                    imageCount = images.size
                )
            )

            return null
        }

        val response = result.getOrThrow()

        emit(
            StepResult(
                step = step,
                phase = phase,
                message = "Got response",
                promptSnippet = prompt.takeLast(200),
                response = response,
                durationMs = duration,
                imageCount = images.size
            )
        )

        return response
    }

    private suspend fun runLoop(instruction: String) {
        val infoPool = InfoPool(instruction = instruction)
        val maxSteps = config.maxSteps
        val agentMode = config.agentMode
        val useNormalized = config.coordType == "normalized"

        // Classify once. Observation-only tasks must always use Manager.
        val observationOnly = isObservationOnlyRequest(instruction)

        val (screenWidth, screenHeight) = controller.getScreenSize()

        for (step in 0 until maxSteps) {
            currentCoroutineContext().ensureActive()

            emit(
                StepResult(
                    step,
                    "screenshot",
                    "Capturing screenshot…"
                )
            )

            val screenshotBefore = captureWithRetry()

            if (screenshotBefore == null) {
                emit(
                    StepResult(
                        step,
                        "error",
                        "Failed to capture screenshot"
                    )
                )
                return
            }

            var annotatedScreenshot: Bitmap? = null
            var screenshotAfter: Bitmap? = null

            try {
                emit(
                    StepResult(
                        step,
                        "screenshot",
                        "Screenshot captured (${screenshotBefore.width}x${screenshotBefore.height})"
                    )
                )

                currentCoroutineContext().ensureActive()

                val uiDetection =
    com.mobileagent.app.controller.UiElementDetector
        .detectElements()

val uiElements = uiDetection.elements

                annotatedScreenshot =
                    if (uiElements.isNotEmpty()) {
                        com.mobileagent.app.controller.UiElementDetector
                            .annotateScreenshot(
                                screenshotBefore,
                                uiElements
                            )
                    } else {
                        screenshotBefore
                    }

                val screenshotForApi =
                    annotatedScreenshot ?: screenshotBefore

                val elementListText =
    com.mobileagent.app.controller.UiElementDetector
        .buildElementListText(uiElements)

val diagnosticText =
    com.mobileagent.app.controller.UiElementDetector
        .buildDiagnosticsText(
            uiElements,
            uiDetection.windowDiagnostics
        )

                emit(
    StepResult(
        step = step,
        phase = "screenshot",
        message = "Detected ${uiElements.size} UI elements",
        response = if (diagnosticText.isNotBlank()) {
    diagnosticText
} else {
    "ACCESSIBILITY_DIAGNOSTIC: No visible UI elements or readable text were returned."
}
    )
)

                checkErrorThreshold(infoPool)

                val needsManager = observationOnly || when (agentMode) {
                    0 -> {
                        step == 0 ||
                            infoPool.plan.isEmpty() ||
                            infoPool.errorFlagPlan
                    }

                    1 -> {
                        step == 0 ||
                            infoPool.plan.isEmpty() ||
                            infoPool.errorFlagPlan ||
                            (
                                infoPool.actionOutcomes.isNotEmpty() &&
                                    infoPool.actionOutcomes.last() != "A"
                                )
                    }

                    else -> true
                }

                var managerResponseForObservation: String? = null

                if (needsManager) {
                    currentCoroutineContext().ensureActive()
val managerPrompt = buildString {
    append(manager.getPrompt(infoPool))
    appendLine()

    if (elementListText.isNotBlank()) {
        appendLine("CURRENT SCREEN UI ELEMENTS:")
        appendLine(elementListText)
        appendLine()
    }

    appendLine("OUTPUT FORMAT:")
    appendLine("Return exactly these two sections, using the exact headings ### Thought ### and ### Plan ###.")
    appendLine("The Thought section must contain your actual screen analysis or response in Simplified Chinese.")
    appendLine("The Plan section must contain the action plan in Simplified Chinese, or exactly Finished when no action is needed.")
    appendLine()
    appendLine("### Thought ###")
}

                    val managerResponse = callApi(
                        step,
                        "manager",
                        managerPrompt,
                        listOf(screenshotForApi)
                    )

                    if (managerResponse == null) {
                        return
                    }

                    managerResponseForObservation = managerResponse

                    currentCoroutineContext().ensureActive()

                    manager.parseResponse(
                        managerResponse,
                        infoPool
                    )

                    val planTrimmed = infoPool.plan.trim()

                    if (
                        !observationOnly &&
                        planTrimmed.startsWith(
                            "Finished",
                            ignoreCase = true
                        )
                    ) {
                        emit(
                            StepResult(
                                step,
                                "finished",
                                "Task completed: ${infoPool.finishThought}"
                            )
                        )
                        return
                    }

                    infoPool.errorFlagPlan = false
                }

                // HARD SAFETY GUARD:
                // Observation-only requests must never reach the Executor.
                if (observationOnly) {
                    val answer = extractObservationAnswer(
                        managerResponseForObservation,
                        infoPool
                    )

                    emit(
                        StepResult(
                            step = step,
                            phase = "answer",
                            message = "Answer: $answer",
                            response = answer
                        )
                    )

                    Log.i(
                        TAG,
                        "Observation-only request: Executor blocked"
                    )

                    return
                }

                currentCoroutineContext().ensureActive()
val executorPrompt = buildString {
    append(executor.getPrompt(infoPool))
    appendLine()

    if (elementListText.isNotBlank()) {
        appendLine("CURRENT SCREEN UI ELEMENTS:")
        appendLine(elementListText)
        appendLine()
        appendLine("IMPORTANT: The coordinates in the element list above are the ACTUAL screen coordinates.")
        appendLine("Use the center(x, y) values directly in your action.")
        appendLine("These are more accurate than estimating from the image.")
        appendLine("For example, if element [3] shows center(540, 1200), use {\"action\": \"click\", \"coordinate\": [540, 1200]}.")
        appendLine()
    }

    appendLine("OUTPUT FORMAT:")
    appendLine("Return exactly these three sections. Keep the section headings exactly as written.")
    appendLine()
    appendLine("### Thought ###")
    appendLine("用简体中文简要说明下一步操作及原因。")
    appendLine()
    appendLine("### Action ###")
    appendLine("只输出一个 JSON 动作对象，保留规定的 JSON 字段名，不要添加 Markdown 代码块。")
    appendLine()
    appendLine("### Description ###")
    appendLine("用简体中文简要描述动作本身，不要描述预期结果。")
}

                val executorResponse = callApi(
                    step,
                    "executor",
                    executorPrompt,
                    listOf(screenshotForApi)
                )

                if (executorResponse == null) {
                    return
                }

                currentCoroutineContext().ensureActive()

                executor.parseResponse(
                    executorResponse,
                    infoPool
                )

                var action =
                    JsonActionParser.parseAction(executorResponse)

                val actionMap =
                    JsonActionParser.extractActionMap(executorResponse)

                if (action is AgentAction.Finished) {
                    emit(
                        StepResult(
                            step,
                            "finished",
                            "Task completed by executor"
                        )
                    )
                    return
                }

                if (action is AgentAction.Answer) {
                    emit(
                        StepResult(
                            step,
                            "answer",
                            "Answer: ${(action as AgentAction.Answer).text}"
                        )
                    )
                    return
                }

                if (
                    useNormalized &&
                    action !is AgentAction.Invalid
                ) {
                    action = CoordinateConverter.convertAction(
                        action,
                        screenWidth,
                        screenHeight
                    )
                } else if (
                    !useNormalized &&
                    action !is AgentAction.Invalid
                ) {
                    val matchesElement =
                        isFromElementList(action, uiElements)

                    if (!matchesElement) {
                        val (scaleX, scaleY) =
                            com.mobileagent.app.api.ImageEncoder
                                .getScaleFactors(screenshotBefore)

                        action = scaleAction(
                            action,
                            scaleX,
                            scaleY
                        )
                    }
                }

                infoPool.lastAction =
                    actionMap ?: action.toMap()

                infoPool.actionHistory.add(
                    infoPool.lastAction!!
                )

                infoPool.summaryHistory.add(
                    infoPool.lastSummary
                )

                emit(
                    StepResult(
                        step,
                        "execute",
                        "Executing: ${infoPool.lastSummary} | " +
                            "Action: ${infoPool.lastAction}"
                    )
                )

                currentCoroutineContext().ensureActive()

                executeAction(action)

                val waitMs =
                    if (step == 0) 8000L else 2000L

                delay(waitMs)

                currentCoroutineContext().ensureActive()

                val skipReflector = when (agentMode) {
                    0 -> {
                        action is AgentAction.SystemButton ||
                            action is AgentAction.Type
                    }

                    1 -> {
                        action is AgentAction.SystemButton
                    }

                    else -> false
                }

                if (skipReflector) {
                    infoPool.actionOutcomes.add("A")
                    infoPool.errorDescriptions.add("None")
                    updateProgress(infoPool)
                    continue
                }

                val capturedAfter = captureWithRetry()

                // Register the bitmap for cleanup before checking cancellation.
                // Otherwise cancellation here could leave it unrecycled.
                screenshotAfter = capturedAfter

                currentCoroutineContext().ensureActive()

                if (capturedAfter == null) {
                    emit(
                        StepResult(
                            step,
                            "error",
                            "Failed to capture screenshot after action"
                        )
                    )
                    return
                }

                val reflectorPrompt =
                    reflector.getPrompt(infoPool)

                val reflectorResponse = callApi(
                    step,
                    "reflector",
                    reflectorPrompt,
                    listOf(
                        screenshotBefore,
                        capturedAfter
                    )
                )

                if (reflectorResponse == null) {
                    infoPool.actionOutcomes.add("C")
                    infoPool.errorDescriptions.add("API call failed")
                    continue
                }

                currentCoroutineContext().ensureActive()

                reflector.parseResponse(
                    reflectorResponse,
                    infoPool
                )

                infoPool.actionOutcomes.add(
                    reflector.lastOutcome
                )

                infoPool.errorDescriptions.add(
                    reflector.lastErrorDescription
                )

                if (reflector.lastOutcome == "A") {
                    updateProgress(infoPool)
                }

                if (
                    config.enableNotetaker &&
                    reflector.lastOutcome == "A"
                ) {
                    currentCoroutineContext().ensureActive()

                    val notetakerPrompt =
                        notetaker.getPrompt(infoPool)

                    callApi(
                        step,
                        "notetaker",
                        notetakerPrompt,
                        listOf(capturedAfter)
                    )?.let {
                        notetaker.parseResponse(
                            it,
                            infoPool
                        )
                    }
                }
            } finally {
                // Recycle each bitmap exactly once.
                val annotated = annotatedScreenshot

                if (
                    annotated != null &&
                    annotated !== screenshotBefore &&
                    !annotated.isRecycled
                ) {
                    annotated.recycle()
                }

                val after = screenshotAfter

                if (
                    after != null &&
                    after !== screenshotBefore &&
                    after !== annotated &&
                    !after.isRecycled
                ) {
                    after.recycle()
                }

                if (!screenshotBefore.isRecycled) {
                    screenshotBefore.recycle()
                }
            }
        }

        emit(
            StepResult(
                -1,
                "done",
                "Agent loop finished ($maxSteps steps reached)"
            )
        )
    }

    /**
     * Detects requests that ask only for screen observation or description.
     * An explicit follow-up action request takes priority and disables this guard.
     */
    private fun isObservationOnlyRequest(instruction: String): Boolean {
        val normalized = instruction
            .lowercase()
            .replace(Regex("\\s+"), " ")
            .trim()

        val observationPhrases = listOf(
            "只观察",
            "仅观察",
            "只查看",
            "仅查看",
            "只描述",
            "仅描述",
            "只读取",
            "仅读取",
            "观察当前屏幕",
            "观察当前手机屏幕",
            "描述当前屏幕",
            "描述当前手机屏幕",
            "描述屏幕",
            "读取当前屏幕",
            "识别当前屏幕",
            "observe only",
            "only observe",
            "observation-only",
            "describe the current screen",
            "describe the screen",
            "read the screen"
        )

        val hasObservationIntent =
            observationPhrases.any { normalized.contains(it) }

        if (!hasObservationIntent) {
            return false
        }

        // If the user also explicitly asks for a subsequent action,
        // treat it as an interactive task rather than observation-only.
        val explicitActionPattern = Regex(
            """(?:然后|接着|随后|再|并且|并|then|next|after that)\s*(?:请)?\s*(?:点击|打开|进入|启动|选择|输入|滑动|返回|关闭|确认|按下|tap|click|open|enter|launch|select|type|swipe|press)|(?:请|帮我|替我|please|help me)\s*(?:点击|打开|进入|启动|选择|输入|滑动|返回|关闭|确认|按下|tap|click|open|enter|launch|select|type|swipe|press)""",
            RegexOption.IGNORE_CASE
        )

        return !explicitActionPattern.containsMatchIn(normalized)
    }

    /**
     * Extracts the actual screen description from Manager's Thought section.
     * Falls back to InfoPool and then to cleaned raw response text.
     */
    
private fun extractObservationAnswer(
    managerResponse: String?,
    infoPool: InfoPool
): String {
    val response = managerResponse.orEmpty()

    val placeholderMarkers = listOf(
        "[analysis of the current screen",
        "for observation-only requests, provide the actual answer here",
        "[your detailed reasoning",
        "[your answer here]",
        "[insert answer here]"
    )

    fun cleanCandidate(candidate: String): String {
        val cleaned = candidate.trim()
        val normalized = cleaned
            .lowercase()
            .replace(Regex("\\s+"), " ")

        if (cleaned.isBlank()) {
            return ""
        }

        if (placeholderMarkers.any { normalized.contains(it) }) {
            return ""
        }

        return cleaned
    }

    val thought = Regex(
        "(?is)###\\s*Thought\\s*###\\s*(.*?)(?=###\\s*Plan\\s*###|$)"
    )
        .find(response)
        ?.groupValues
        ?.get(1)
        ?.trim()
        .orEmpty()

    cleanCandidate(thought).let {
        if (it.isNotBlank()) {
            return it
        }
    }

    cleanCandidate(infoPool.finishThought).let {
        if (it.isNotBlank()) {
            return it
        }
    }

    val cleanedResponse = Regex(
        "(?is)###\\s*Plan\\s*###.*$"
    )
        .replace(response, "")
        .replace(
            Regex("(?i)###\\s*Thought\\s*###"),
            ""
        )
        .trim()

    cleanCandidate(cleanedResponse).let {
        if (it.isNotBlank()) {
            return it
        }
    }

    return "模型没有返回有效的屏幕描述。请检查 Manager 原始响应。"
}


    private fun isFromElementList(
        action: AgentAction,
        elements: List<com.mobileagent.app.controller.UiElement>
    ): Boolean {
        val (x, y) = when (action) {
            is AgentAction.Click -> action.x to action.y
            is AgentAction.LongPress -> action.x to action.y
            else -> return false
        }

        return elements.any { element ->
            val centerX =
                (element.bounds.left + element.bounds.right) / 2

            val centerY =
                (element.bounds.top + element.bounds.bottom) / 2

            val tolerance = 30

            (
                Math.abs(x - centerX) < tolerance &&
                    Math.abs(y - centerY) < tolerance
                ) || element.bounds.contains(x, y)
        }
    }

    private fun scaleAction(
        action: AgentAction,
        scaleX: Float,
        scaleY: Float
    ): AgentAction {
        if (scaleX == 1f && scaleY == 1f) {
            return action
        }

        return when (action) {
            is AgentAction.Click -> AgentAction.Click(
                (action.x * scaleX).toInt(),
                (action.y * scaleY).toInt()
            )

            is AgentAction.LongPress -> AgentAction.LongPress(
                (action.x * scaleX).toInt(),
                (action.y * scaleY).toInt()
            )

            is AgentAction.Swipe -> AgentAction.Swipe(
                (action.x1 * scaleX).toInt(),
                (action.y1 * scaleY).toInt(),
                (action.x2 * scaleX).toInt(),
                (action.y2 * scaleY).toInt()
            )

            else -> action
        }
    }

    private suspend fun executeAction(action: AgentAction) {
        currentCoroutineContext().ensureActive()

        when (action) {
            is AgentAction.Click -> {
                controller.tap(action.x, action.y)
            }

            is AgentAction.LongPress -> {
                controller.longPress(
                    action.x,
                    action.y
                )
            }

            is AgentAction.Swipe -> {
                controller.swipe(
                    action.x1,
                    action.y1,
                    action.x2,
                    action.y2
                )
            }

            is AgentAction.Type -> {
                controller.typeText(action.text)
            }

            is AgentAction.SystemButton -> {
                when (action.button) {
                    AgentAction.ButtonType.Back ->
                        controller.pressBack()

                    AgentAction.ButtonType.Home ->
                        controller.pressHome()

                    AgentAction.ButtonType.Enter ->
                        controller.pressEnter()
                }
            }

            is AgentAction.Wait -> {
                delay(2000)
            }

            else -> {
                Log.w(TAG, "Unhandled action: $action")
            }
        }
    }

    private suspend fun captureWithRetry(
        maxRetries: Int = 5
    ): Bitmap? {
        val context = currentCoroutineContext()

        for (i in 0 until maxRetries) {
            context.ensureActive()

            val bitmap = controller.captureScreenshot()

            try {
                context.ensureActive()
            } catch (e: CancellationException) {
                if (
                    bitmap != null &&
                    !bitmap.isRecycled
                ) {
                    bitmap.recycle()
                }
                throw e
            }

            if (bitmap != null) {
                return bitmap
            }

            delay(500)
        }

        return null
    }

    private fun checkErrorThreshold(infoPool: InfoPool) {
        val outcomes = infoPool.actionOutcomes

        if (outcomes.size >= infoPool.errToManagerThresh) {
            val recent =
                outcomes.takeLast(infoPool.errToManagerThresh)

            if (recent.all { it == "B" || it == "C" }) {
                infoPool.errorFlagPlan = true
            }
        }
    }

    private fun updateProgress(infoPool: InfoPool) {
        val plan = infoPool.plan

        val lines = plan.lines().filter {
            it.isNotBlank()
        }

        if (lines.isNotEmpty()) {
            val completed = lines.first()

            infoPool.completedPlan += "\n$completed"

            val remaining =
                lines.drop(1).joinToString("\n")

            infoPool.plan = remaining

            if (remaining.isNotBlank()) {
                val nextLines =
                    remaining.lines().filter {
                        it.isNotBlank()
                    }

                if (nextLines.isNotEmpty()) {
                    infoPool.currentSubgoal =
                        nextLines.first().replace(
                            Regex("^\\d+\\.?\\s*"),
                            ""
                        )
                }
            }

            infoPool.progressStatus =
                "Completed: ${completed.trim()}"
        }
    }

    private suspend fun emit(result: StepResult) {
        _stepResults.emit(result)
    }

    companion object {
        private const val TAG = "AgentLoop"
    }
}
