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

        appendLine("OBSERVATION-ONLY REQUESTS:")
        appendLine("If the user only asks you to describe, identify, read, explain, or analyze the current screen, and does not request any interaction:")
        appendLine("- Do not perform any operation.")
        appendLine("- Do not create an action plan.")
        appendLine("- Put the screen description and answer in the Thought section.")
        appendLine("- Set the Plan section to exactly: Finished")
        appendLine("- Do not press Home, Back, or any other button.")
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
        appendLine("Output format:")
        appendLine()
        appendLine("### Thought ###")
        appendLine("[Analysis of the current screen and the user's request. For observation-only requests, provide the actual answer here.]")
        appendLine()
        appendLine("### Plan ###")
        appendLine("[Numbered action plan, or exactly Finished if no action is needed or the task is complete.]")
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
