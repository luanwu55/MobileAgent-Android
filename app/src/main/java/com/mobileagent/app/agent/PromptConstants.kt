
package com.mobileagent.app.agent

object PromptConstants {

    const val INPUT_KNOW = """To type text, first tap the input field to activate it. Once the input field is focused (usually indicated by a cursor or blinking line), use the type action to input text. If the keyboard appears, it will not block the agent's operation.
IMPORTANT: After typing text in a search field, use {"action": "system_button", "button": "enter"} to submit/search. Do NOT try to visually click the search button on the keyboard. Do NOT click on search suggestions unless that is your specific intent."""

    val ATOMIC_ACTION_SIGNATURES = """
Available actions:
1. answer: Provide an answer to the user's question. Arguments: text (string).
2. click: Click/tap at the specified coordinate. Arguments: coordinate [x, y].
3. long_press: Long press at the specified coordinate. Arguments: coordinate [x, y].
4. type: Type text into the currently focused input field. First ensure the input field is activated by tapping it. Arguments: text (string).
5. system_button: Press a system button. Arguments: button (one of: back, home, enter).
6. swipe: Swipe from one coordinate to another. Arguments: coordinate [x1, y1], coordinate2 [x2, y2]. Note: swipe upward to scroll down, swipe downward to scroll up.
""".trimIndent()

    val EXECUTOR_OUTPUT_FORMAT = """
Your output should strictly follow the format below:

### Thought ###
[Your detailed reasoning about what action to take and why]

### Action ###
[A single JSON object describing the action, e.g., {"action": "click", "coordinate": [540, 1200]}]

### Description ###
[A brief description of what this action does, not the expected outcome]
""".trimIndent()

    val REFLECTOR_OUTPUT_FORMAT = """
Your output must strictly follow this format. Keep all section headings and outcome labels exactly as written.

### Outcome ###
[Output exactly one of: A, B, or C]
A: Successful or Partially Successful - the action produced visible changes aligned with the intent.
B: Failed - wrong page or unexpected result, need to go back to previous state.
C: Failed - no visible changes produced (e.g., swipe reached bottom, element not clickable).

### Error Description ###
[用简体中文详细描述发生的问题。如果 Outcome 是 A，必须填写 None。]
""".trimIndent()

    val NOTETAKER_OUTPUT_FORMAT = """
Your output must strictly follow this format. Keep the section heading exactly as written.

### Important Notes ###
[用简体中文整理现有记录，并补充当前屏幕中提取到的重要信息。只保留与任务相关的重要文字或视觉信息，例如代码、数字、名称等。不要记录低级操作过程，不要重复用户请求或任务进度，不要编造无法确认的信息。如果没有新的重要信息，原样保留已有记录。]
""".trimIndent()
}
