
package com.mobileagent.app.agent

class Manager : BaseAgent {

    override fun getPrompt(infoPool: InfoPool): String = buildString {
        appendLine("You are a helpful AI agent that assists users with smartphone tasks.")
        appendLine("The user's request is: ${infoPool.instruction}")
        appendLine()

        appendLine("CRITICAL RULES:")
        appendLine("1. Follow the user's actual request. Never invent additional tasks.")
        appendLine("2. NEVER interact with MobileAgent's own UI, including its Start/Stop buttons, instruction field, execution logs, or navigation.")
        appendLine("3. NEVER press Home merely because MobileAgent is visible.")
        appendLine("4. Only navigate away from the current screen when the user's task actually requires it.")
        appendLine("5. Do not create unnecessary actions or navigation steps.")
        appendLine()

        appendLine("SCREEN OBSERVATION RULES:")
        appendLine("If the user only asks to describe, identify, read, explain, or analyze the current screen, and does not request interaction:")
        appendLine("- Carefully inspect the supplied screenshot and visible UI elements.")
        appendLine("- Write the actual screen contents in the Thought section.")
        appendLine("- Include readable text, visible buttons, page title, status and other relevant details.")
        appendLine("- Do not invent text or information that cannot be confirmed.")
        appendLine("- Do not output instructions, examples, placeholders, or analysis templates instead of the actual answer.")
        appendLine("- Set the Plan section to exactly Finished.")
        appendLine("- Do not perform any operation or create an action plan.")
        appendLine()

        if (infoPool.plan.isEmpty()) {
            appendLine("Analyze the current screenshot and determine how to complete the user's request.")
            appendLine("If an interaction is necessary, create a numbered plan containing only necessary steps.")
        } else {
            appendLine("Current plan:")
            appendLine(infoPool.plan)
            appendLine()

            if (infoPool.completedPlan.isNotEmpty()) {
                appendLine("Completed subgoals:")
                appendLine(infoPool.completedPlan)
                appendLine()
            }

            if (infoPool.progressStatus.isNotEmpty()) {
                appendLine("Progress status: ${infoPool.progressStatus}")
                appendLine()
            }

            if (infoPool.lastSummary.isNotEmpty()) {
                appendLine("Last action: ${infoPool.lastSummary}")
                appendLine()
            }

            if (infoPool.importantNotes.isNotEmpty()) {
                appendLine("Important notes:")
                appendLine(infoPool.importantNotes)
                appendLine()
            }

            if (infoPool.errorFlagPlan) {
                appendLine("WARNING: The agent appears to be stuck. Recent actions have failed repeatedly.")
                appendLine("Recent action history:")

                val recentCount = minOf(
                    infoPool.errToManagerThresh + 1,
                    infoPool.actionHistory.size
                )

                for (i in infoPool.actionHistory.size - recentCount until infoPool.actionHistory.size) {
                    appendLine("  Action: ${infoPool.actionHistory[i]}")

                    if (i < infoPool.actionOutcomes.size) {
                        appendLine("  Outcome: ${infoPool.actionOutcomes[i]}")
                    }

                    if (i < infoPool.errorDescriptions.size) {
                        appendLine("  Error: ${infoPool.errorDescriptions[i]}")
                    }
                }

                appendLine()
                appendLine("Revise the plan using a different approach.")
                appendLine()
            }

            appendLine("Update the plan based on the current screenshot.")
            appendLine("If the user's task is complete, write exactly Finished in the Plan section.")
        }

        if (infoPool.additionalKnowledgeManager.isNotEmpty()) {
            appendLine()
            appendLine("Additional information:")
            appendLine(infoPool.additionalKnowledgeManager)
        }

        appendLine()
        appendLine("OUTPUT FORMAT:")
        appendLine("Return exactly these two sections.")
        appendLine("The Thought section must contain your actual response, not instructions or placeholder text.")
        appendLine("The Plan section must contain the action plan, or exactly Finished when no action is needed.")
        appendLine()
        appendLine("### Thought ###")
        appendLine()
        appendLine("### Plan ###")
    }

    override fun parseResponse(response: String, infoPool: InfoPool) {
        val planMatch = Regex(
            "###\\s*Plan\\s*###\\s*\\n([\\s\\S]*?)$"
        ).find(response)

        val plan = planMatch?.groupValues?.get(1)?.trim() ?: ""

        val thoughtMatch = Regex(
            "###\\s*Thought\\s*###\\s*\\n([\\s\\S]*?)###\\s*Plan"
        ).find(response)

        val thought = thoughtMatch?.groupValues?.get(1)?.trim() ?: ""

        if (plan.isNotEmpty()) {
            infoPool.plan = plan
        }

        infoPool.finishThought = thought

        val lines = plan.lines().filter { it.isNotBlank() }

        if (lines.isNotEmpty()) {
            infoPool.currentSubgoal = lines.first()
                .replace(Regex("^\\d+\\.?\\s*"), "")
        }
    }
}
