
package com.mobileagent.app.controller

import android.graphics.*
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import com.mobileagent.app.service.AgentAccessibilityService

data class UiElement(
    val index: Int,
    val text: String,
    val className: String,
    val bounds: Rect,
    val isClickable: Boolean,
    val isScrollable: Boolean,
    val contentDescription: String
)

data class UiDetectionResult(
    val elements: List<UiElement>,
    val windowDiagnostics: List<String>
)

object UiElementDetector {

    private const val MAX_NODES = 5000
    private const val MAX_DIAGNOSTICS = 600

    fun detectElements(): UiDetectionResult {
        val service = AgentAccessibilityService.instance
            ?: return UiDetectionResult(
                emptyList(),
                listOf("ACCESSIBILITY_SERVICE: NOT_RUNNING")
            )

        val elements = mutableListOf<UiElement>()
        val diagnostics = mutableListOf<String>()

        var index = 0
        var visitedNodes = 0

        val windows = try {
            service.windows
        } catch (e: Exception) {
            diagnostics.add(
                "WINDOW_QUERY_FAILED: ${e.javaClass.simpleName}: ${e.message}"
            )
            emptyList()
        }

        if (windows.isEmpty()) {
            diagnostics.add("INTERACTIVE_WINDOWS: EMPTY")

            val root = try {
                service.rootInActiveWindow
            } catch (e: Exception) {
                diagnostics.add(
                    "ACTIVE_ROOT_FAILED: ${e.javaClass.simpleName}: ${e.message}"
                )
                null
            }

            if (root != null) {
                try {
                    diagnostics.add(
                        "TARGET_WINDOW package=${root.packageName}" +
                            " class=${root.className}" +
                            " children=${root.childCount}"
                    )

                    traverseNode(
                        root,
                        elements,
                        { index++ },
                        { visitedNodes++ },
                        { visitedNodes < MAX_NODES },
                        0,
                        "0",
                        diagnostics
                    )
                } finally {
                    root.recycle()
                }
            } else {
                diagnostics.add("ACTIVE_ROOT: NULL")
            }
        } else {
            diagnostics.add("INTERACTIVE_WINDOWS: ${windows.size}")

            var selectedWindow: AccessibilityWindowInfo? = null

            try {
                for (window in windows) {
                    try {
                        diagnostics.add(
                            "WINDOW_SUMMARY" +
                                " id=${window.id}" +
                                " type=${window.type}" +
                                " layer=${window.layer}" +
                                " active=${window.isActive}" +
                                " focused=${window.isFocused}"
                        )

                        if (window.isFocused) {
                            selectedWindow = window
                            break
                        }
                    } catch (e: Exception) {
                        diagnostics.add(
                            "WINDOW_SUMMARY_FAILED: " +
                                "${e.javaClass.simpleName}: ${e.message}"
                        )
                    }
                }

                if (selectedWindow == null) {
                    selectedWindow = windows.firstOrNull {
                        try {
                            it.isActive
                        } catch (_: Exception) {
                            false
                        }
                    }
                }

                if (selectedWindow == null) {
                    diagnostics.add("TARGET_WINDOW: NOT_FOUND")
                } else {
                    val root = try {
                        selectedWindow.root
                    } catch (e: Exception) {
                        diagnostics.add(
                            "TARGET_ROOT_FAILED: " +
                                "${e.javaClass.simpleName}: ${e.message}"
                        )
                        null
                    }

                    if (root != null) {
                        try {
                            diagnostics.add(
                                "TARGET_WINDOW" +
                                    " id=${selectedWindow.id}" +
                                    " package=${root.packageName}" +
                                    " class=${root.className}" +
                                    " children=${root.childCount}"
                            )

                            diagnostics.add("GAME_NODE_TREE_BEGIN")

                            traverseNode(
                                root,
                                elements,
                                { index++ },
                                { visitedNodes++ },
                                { visitedNodes < MAX_NODES },
                                0,
                                "0",
                                diagnostics
                            )
                        } finally {
                            root.recycle()
                        }
                    } else {
                        diagnostics.add("TARGET_ROOT: NULL")
                    }
                }
            } finally {
                for (window in windows) {
                    try {
                        window.recycle()
                    } catch (_: Exception) {
                    }
                }
            }
        }

        diagnostics.add("GAME_NODES_VISITED: $visitedNodes")
        diagnostics.add("TOTAL_ELEMENTS_DETECTED: ${elements.size}")

        if (visitedNodes >= MAX_NODES) {
            diagnostics.add("NODE_LIMIT_REACHED: $MAX_NODES")
        }

        return UiDetectionResult(
            elements = elements,
            windowDiagnostics = diagnostics
        )
    }

    fun annotateScreenshot(
        bitmap: Bitmap,
        elements: List<UiElement>
    ): Bitmap {
        val annotated = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(annotated)

        val boxPaint = Paint().apply {
            color = Color.RED
            style = Paint.Style.STROKE
            strokeWidth = 3f
            isAntiAlias = true
        }

        val labelBgPaint = Paint().apply {
            color = Color.RED
            style = Paint.Style.FILL
        }

        val labelTextPaint = Paint().apply {
            color = Color.WHITE
            textSize = 28f
            typeface = Typeface.DEFAULT_BOLD
            isAntiAlias = true
        }

        for (el in elements) {
            canvas.drawRect(el.bounds, boxPaint)

            val label = "[${el.index}]"
            val textWidth = labelTextPaint.measureText(label)

            val labelRect = RectF(
                el.bounds.left.toFloat(),
                el.bounds.top.toFloat() - 32f,
                el.bounds.left + textWidth + 8f,
                el.bounds.top.toFloat()
            )

            if (labelRect.top < 0) {
                labelRect.offset(0f, 32f)
            }

            canvas.drawRect(labelRect, labelBgPaint)

            canvas.drawText(
                label,
                labelRect.left + 4f,
                labelRect.bottom - 6f,
                labelTextPaint
            )
        }

        return annotated
    }

    fun buildElementListText(
        elements: List<UiElement>,
    
fun buildElementListText(
    elements: List<UiElement>
): String {
    return buildString {
        appendLine("Detected UI elements on screen:")

        if (elements.isEmpty()) {
            appendLine("No visible UI elements detected.")
            return@buildString
        }

        val maxElements = 80
        val maxChars = 8000
        var included = 0

        for (el in elements.take(maxElements)) {
            val type = el.className.substringAfterLast(".")

            val text = when {
                el.text.isNotBlank() ->
                    "\"${el.text.take(50)}\""

                el.contentDescription.isNotBlank() ->
                    "desc:\"${el.contentDescription.take(50)}\""

                else ->
                    "(no text)"
            }

            val center =
                "${(el.bounds.left + el.bounds.right) / 2}, " +
                    "${(el.bounds.top + el.bounds.bottom) / 2}"

            val flags = buildList {
                if (el.isClickable) add("clickable")
                if (el.isScrollable) add("scrollable")
            }.joinToString(",")

            val line =
                "[${el.index}] $type $text " +
                    "at center($center) " +
                    "bounds(${el.bounds}) $flags\n"

            if (length + line.length > maxChars) {
                appendLine("UI_ELEMENT_LIMIT_REACHED: $maxChars characters")
                break
            }

            append(line)
            included++
        }

        if (elements.size > included) {
            appendLine(
                "UI_ELEMENTS_TRUNCATED: included=$included total=${elements.size}"
            )
        }
    }
}

fun buildDiagnosticsText(
    elements: List<UiElement>,
    windowDiagnostics: List<String>
): String {
    return buildString {
        appendLine("ACCESSIBILITY WINDOW DIAGNOSTICS:")

        for (diagnostic in windowDiagnostics) {
            appendLine(diagnostic)
        }

        appendLine()
        append(buildElementListText(elements))
    }
}


    private fun safeValue(value: Any?): String {
        return try {
            value?.toString()
                ?.replace("\n", " ")
                ?.replace("\r", " ")
                ?.take(100)
                ?: ""
        } catch (e: Exception) {
            "<ERROR:${e.javaClass.simpleName}>"
        }
    }

    private fun traverseNode(
        node: AccessibilityNodeInfo,
        elements: MutableList<UiElement>,
        nextIndex: () -> Int,
        onVisited: () -> Unit,
        canContinue: () -> Boolean,
        depth: Int,
        path: String,
        diagnostics: MutableList<String>
    ) {
        if (!canContinue()) return

        onVisited()

        if (diagnostics.size < MAX_DIAGNOSTICS) {
            try {
                val bounds = Rect()
                node.getBoundsInScreen(bounds)

                diagnostics.add(
                    "NODE" +
                        " depth=$depth" +
                        " path=$path" +
                        " class=${safeValue(node.className)}" +
                        " text=${safeValue(node.text)}" +
                        " desc=${safeValue(node.contentDescription)}" +
                        " viewId=${safeValue(node.viewIdResourceName)}" +
                        " bounds=${bounds.toShortString()}" +
                        " visible=${node.isVisibleToUser}" +
                        " clickable=${node.isClickable}" +
                        " focusable=${node.isFocusable}" +
                        " focused=${node.isFocused}" +
                        " scrollable=${node.isScrollable}" +
                        " enabled=${node.isEnabled}" +
                        " children=${node.childCount}"
                )
            } catch (e: Exception) {
                diagnostics.add(
                    "NODE_READ_FAILED path=$path " +
                        "${e.javaClass.simpleName}: ${e.message}"
                )
            }
        }

        try {
            val text = node.text?.toString() ?: ""
            val description =
                node.contentDescription?.toString() ?: ""

            val dominated =
                node.isClickable ||
                    node.isScrollable ||
                    text.isNotBlank() ||
                    description.isNotBlank()

            if (dominated && node.isVisibleToUser) {
                val bounds = Rect()
                node.getBoundsInScreen(bounds)

                if (bounds.width() > 10 && bounds.height() > 10) {
                    elements.add(
                        UiElement(
                            index = nextIndex(),
                            text = text.take(50),
                            className = node.className?.toString() ?: "",
                            bounds = bounds,
                            isClickable = node.isClickable,
                            isScrollable = node.isScrollable,
                            contentDescription =
                                description.take(50)
                        )
                    )
                }
            }
        } catch (e: Exception) {
            if (diagnostics.size < MAX_DIAGNOSTICS) {
                diagnostics.add(
                    "NODE_ELEMENT_READ_FAILED path=$path " +
                        "${e.javaClass.simpleName}: ${e.message}"
                )
            }
        }

        val childCount = try {
            node.childCount
        } catch (e: Exception) {
            if (diagnostics.size < MAX_DIAGNOSTICS) {
                diagnostics.add(
                    "CHILD_COUNT_FAILED path=$path " +
                        "${e.javaClass.simpleName}: ${e.message}"
                )
            }
            return
        }

        for (i in 0 until childCount) {
            if (!canContinue()) break

            val childPath = "$path.$i"

            val child = try {
                node.getChild(i)
            } catch (e: Exception) {
                if (diagnostics.size < MAX_DIAGNOSTICS) {
                    diagnostics.add(
                        "CHILD_READ_FAILED path=$childPath " +
                            "${e.javaClass.simpleName}: ${e.message}"
                    )
                }
                null
            } ?: continue

            try {
                traverseNode(
                    child,
                    elements,
                    nextIndex,
                    onVisited,
                    canContinue,
                    depth + 1,
                    childPath,
                    diagnostics
                )
            } finally {
                child.recycle()
            }
        }
    }
}
