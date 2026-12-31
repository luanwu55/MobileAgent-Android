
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

        if (windows.isNotEmpty()) {
            diagnostics.add("INTERACTIVE_WINDOWS: ${windows.size}")

            for (window in windows) {
                try {
                    val root = window.root

                    diagnostics.add(
                        buildString {
                            append("WINDOW")
                            append(" id=${window.id}")
                            append(" type=${window.type}")
                            append(" layer=${window.layer}")
                            append(" active=${window.isActive}")
                            append(" focused=${window.isFocused}")

                            if (root != null) {
                                append(" package=${root.packageName}")
                                append(" rootClass=${root.className}")
                                append(" rootChildren=${root.childCount}")
                            } else {
                                append(" root=NULL")
                            }
                        }
                    )

                    if (root != null) {
                        try {
                            traverseNode(
                                root,
                                elements,
                                { index++ },
                                { visitedNodes++ },
                                { visitedNodes < MAX_NODES }
                            )
                        } finally {
                            root.recycle()
                        }
                    }
                } catch (e: Exception) {
                    diagnostics.add(
                        "WINDOW_READ_FAILED: ${e.javaClass.simpleName}: ${e.message}"
                    )
                } finally {
                    try {
                        window.recycle()
                    } catch (_: Exception) {
                    }
                }
            }
        } else {
            diagnostics.add(
                "INTERACTIVE_WINDOWS: EMPTY; using active window fallback"
            )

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
                        "ACTIVE_ROOT package=${root.packageName}" +
                            " class=${root.className}" +
                            " children=${root.childCount}"
                    )

                    traverseNode(
                        root,
                        elements,
                        { index++ },
                        { visitedNodes++ },
                        { visitedNodes < MAX_NODES }
                    )
                } finally {
                    root.recycle()
                }
            } else {
                diagnostics.add("ACTIVE_ROOT: NULL")
            }
        }

        diagnostics.add("TOTAL_NODES_VISITED: $visitedNodes")
        diagnostics.add("TOTAL_ELEMENTS_DETECTED: ${elements.size}")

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
        windowDiagnostics: List<String>
    ): String {
        return buildString {
            appendLine("ACCESSIBILITY WINDOW DIAGNOSTICS:")

            for (diagnostic in windowDiagnostics) {
                appendLine(diagnostic)
            }

            appendLine()
            appendLine("Detected UI elements on screen:")

            if (elements.isEmpty()) {
                appendLine("No visible UI elements detected.")
                return@buildString
            }

            for (el in elements) {
                val type = el.className.substringAfterLast(".")

                val text = when {
                    el.text.isNotBlank() ->
                        "\"${el.text}\""

                    el.contentDescription.isNotBlank() ->
                        "desc:\"${el.contentDescription}\""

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

                appendLine(
                    "[${el.index}] $type $text " +
                        "at center($center) " +
                        "bounds(${el.bounds}) $flags"
                )
            }
        }
    }

    private fun traverseNode(
        node: AccessibilityNodeInfo,
        elements: MutableList<UiElement>,
        index: () -> Int,
        onVisited: () -> Unit,
        canContinue: () -> Boolean
    ) {
        if (!canContinue()) return

        onVisited()

        try {
            val dominated =
                node.isClickable ||
                    node.isScrollable ||
                    !node.text.isNullOrBlank() ||
                    !node.contentDescription.isNullOrBlank()

            if (dominated && node.isVisibleToUser) {
                val bounds = Rect()
                node.getBoundsInScreen(bounds)

                if (bounds.width() > 10 && bounds.height() > 10) {
                    elements.add(
                        UiElement(
                            index = index(),
                            text = node.text?.toString()?.take(50) ?: "",
                            className = node.className?.toString() ?: "",
                            bounds = bounds,
                            isClickable = node.isClickable,
                            isScrollable = node.isScrollable,
                            contentDescription =
                                node.contentDescription?.toString()?.take(50) ?: ""
                        )
                    )
                }
            }

            val childCount = node.childCount

            for (i in 0 until childCount) {
                if (!canContinue()) break

                val child = try {
                    node.getChild(i)
                } catch (_: Exception) {
                    null
                } ?: continue

                try {
                    traverseNode(
                        child,
                        elements,
                        index,
                        onVisited,
                        canContinue
                    )
                } finally {
                    child.recycle()
                }
            }
        } catch (_: Exception) {
            // A stale or inaccessible node must not abort the whole scan.
        }
    }
}
