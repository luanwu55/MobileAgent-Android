
package com.mobileagent.app.agent

class Executor : BaseAgent {

    override fun getPrompt(infoPool: InfoPool): String = buildString {
        appendLine("You are a helpful agent that assists users with their smartphone tasks.")
        appendLine("The user's request is: ${infoPool.instruction}")
        appendLine()

        appendLine("CRITICAL RULES:")
        appendLine("1. Follow the user's actual request and current plan.")
        appendLine("2. NEVER click or interact with MobileAgent's own UI elements, including Start/Stop buttons, instruction input, execution logs, or bottom navigation.")
        appendLine("3. NEVER press Home merely because MobileAgent is visible.")
        appendLine("4. Only navigate away from the current screen when the user's task actually requires it.")
        appendLine("5. Do not perform actions that are not required by the current subgoal.")
        appendLine("6. You MUST write Thought and Description entirely in Simplified Chinese.")
        appendLine("7. All explanations and action descriptions must use Simplified Chinese.")
        appendLine("8. Preserve original English text only when quoting text actually visible on the screen.")
        appendLine()

        appendLine("Current plan:")
        appendLine(infoPool.plan)
        appendLine()
        appendLine("Current subgoal: ${infoPool.currentSubgoal}")
        appendLine()

        if (infoPool.progressStatus.isNotEmpty()) {
            appendLine("Progress status: ${infoPool.progressStatus}")
            appendLine()
        }

        val historySize = infoPool.actionHistory.size
        if (historySize > 0) {
            appendLine("Recent action history (last ${minOf(5, historySize)} actions):")
            val start = maxOf(0, historySize - 5)
            for (i in start until historySize) {
                appendLine("  Step ${i + 1}:")
                appendLine("    Action: ${infoPool.actionHistory[i]}")
                if (i < infoPool.summaryHistory.size) {
                    appendLine("    Description: ${infoPool.summaryHistory[i]}")
                }
                if (i < infoPool.actionOutcomes.size) {
                    appendLine("    Outcome: ${infoPool.actionOutcomes[i]}")
                }
            }
            appendLine()
        }

        if (infoPool.importantNotes.isNotEmpty()) {
            appendLine("Important notes:")
            appendLine(infoPool.importantNotes)
            appendLine()
        }

        appendLine(PromptConstants.INPUT_KNOW)
        appendLine()

        if (infoPool.additionalKnowledgeExecutor.isNotEmpty()) {
            appendLine("Additional information: ${infoPool.additionalKnowledgeExecutor}")
            appendLine()
        }

        appendLine(PromptConstants.ATOMIC_ACTION_SIGNATURES)
        appendLine()
        appendLine("Based on the current screenshot and the current subgoal, decide the next action to take.")
        appendLine("Do NOT repeat previously failed actions. Try a different approach if the same action failed before.")
    }

    override fun parseResponse(response: String, infoPool: InfoPool) {
        val thoughtMatch = Regex("###\\s*Thought\\s*###\\s*\\n([\\s\\S]*?)###\\s*Action").find(response)
        infoPool.lastActionThought = thoughtMatch?.groupValues?.get(1)?.trim() ?: ""

        val descMatch = Regex("###\\s*Description\\s*###\\s*\\n([\\s\\S]*?)$").find(response)
        infoPool.lastSummary = descMatch?.groupValues?.get(1)?.trim() ?: ""
    }
}
