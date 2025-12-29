from typing import TypedDict, Optional
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatOllama
from langgraph.graph import StateGraph, END
import json
from datetime import datetime


# 1. Ticket State Definition
class TicketState(TypedDict):
    ticket_text: str
    intent: Optional[str]
    priority: Optional[str]
    kb_answer: Optional[str]
    auto_resolvable: Optional[bool]
    recommended_action: Optional[str]


# 2. LLM Inititalization (ChatOllama)
llm = ChatOllama(model="llama3", temperature=0)

# 3. Different Agents
# Agent 1: Ticket Intake
def ticket_intake(state: TicketState):
    return state
    

# Agent 2: Intent Classifier(refund_request, network_issue, account_problem, general_query, billing_issue, technical_support)
def intent_classifier(state: TicketState):
    prompt = f"""
You are a telecom customer support intent classifier.

Choose ONE intent only from:
- refund_request
- network_issue
- account_problem
- general_query
- billing_issue
- technical_support

Ticket: "{state['ticket_text']}"

Return ONLY JSON. No text. No explanation.
Example:
{{"intent":"network_issue"}}
"""

    response = llm.invoke(prompt).content

    intent = "unknown"

    if response:
        response = response.strip()

        # Remove markdown if present
        if response.startswith("```"):
            response = response.replace("```json", "").replace("```", "").strip()

        try:
            data = json.loads(response)
            intent = data.get("intent", "unknown")
        except Exception:
            intent = "unknown"

    # Fallback keyword-based intent detection
    if intent == "unknown":
        text = state["ticket_text"].lower()

        if "refund" in text or "charged twice" in text:
            intent = "refund_request"
        elif "call" in text or "network" in text or "dropping" in text:
            intent = "network_issue"
        elif "password" in text or "account" in text:
            intent = "account_problem"
        elif "bill" in text or "payment" in text:
            intent = "billing_issue"
        elif "technical" in text or "support" in text:
            intent = "technical_support"
        else:
            intent = "general_query"

    state["intent"] = intent
    return state


# Agent 3: Priority Scorer (high, medium, low)
def priority_scorer(state: TicketState):
    intent = state.get("intent", "unknown")

    if intent == "network_issue" or intent == "refund_request":
        state["priority"] = "high"
    elif intent == "account_problem" or intent == "billing_issue":
        state["priority"] = "medium"
    else:
        state["priority"] = "low"

    return state



# Agent 4: Knowledge Base Search(simple dictionary lookup)
KB = {
    "intent": {
        "refund_request": "Refunds are processed in 5–7 business days.",
        "network_issue": "Network issues are monitored 24x7.",
        "account_problem": "Account issues can be resolved by contacting support.",
        "general_query": "General queries can be answered by our support team.",
        "billing_issue": "For billing issues, Contact our customer support.",
        "technical_support": "Technical support is available 24/7 via chat and phone.",
    }
}

def kb_search(state: TicketState):
    intent = state.get("intent", "unknown")
    state["kb_answer"] = KB["intent"].get(intent)
    return state


# Agent 5: Response Generator
def response_generator(state: TicketState):
    if state["kb_answer"] is None:
        state["kb_answer"] = "No relevant knowledge base article found."
        state["auto_resolvable"] = False
    else:
        state["auto_resolvable"] = True
    return state

# Agent 6: Escalation Agent
def escalation_agent(state: TicketState):
    if (not state["auto_resolvable"] or state["intent"] in ["account_takeover", "fraud"]):
        state["recommended_action"] = "human_escalation"
    else:
        state["recommended_action"] = "auto_response"
    return state



# 4. Saving the response to a text file
def save_response_to_txt(result, filename="ticket_response.txt"):
    with open(filename, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 60 + "\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        f.write(f"Ticket Text: {result.get('ticket_text', 'N/A')}\n\n")

        f.write(f"Intent: {result.get('intent', 'N/A')}\n")
        f.write(f"Priority: {result.get('priority', 'N/A')}\n")
        f.write(f"Auto Resolvable: {result.get('auto_resolvable', False)}\n")
        f.write(f"Recommended Action: {result.get('recommended_action', 'N/A')}\n")

        kb_answer = result.get("kb_answer")
        if kb_answer:
            f.write(f"KB Answer: {kb_answer}\n")

        # Helpful separator
        f.write("-" * 60 + "\n")


# 5. Graph Construction(Workflow Definition)
graph = StateGraph(TicketState)

# Add nodes and edges
graph.add_node("intake", ticket_intake)
graph.add_node("intent", intent_classifier)
graph.add_node("priority", priority_scorer)
graph.add_node("kb", kb_search)
graph.add_node("response", response_generator)
graph.add_node("escalation", escalation_agent)

graph.set_entry_point("intake")

graph.add_edge("intake", "intent")
graph.add_edge("intent", "priority")
graph.add_edge("priority", "kb")
graph.add_edge("kb", "response")
graph.add_edge("response", "escalation")
graph.add_edge("escalation", END)

app = graph.compile()

mermaid_code = app.get_graph().draw_mermaid()

with open("ticket_workflow.mmd", "w", encoding="utf-8") as f:
    f.write(mermaid_code)

print("✅ Graph exported as ticket_workflow.mmd (Mermaid)")

# Taking the input ticket text from the user
ticket_text = input("Enter your ticket text: ").strip()


if not ticket_text:
    print("❌ Ticket text cannot be empty.")
    exit()

input_state = {
    "ticket_text": ticket_text,
    "intent": None,
    "priority": None,
    "kb_answer": None,
    "auto_resolvable": None,
    "recommended_action": None
}

result = app.invoke(input_state)

print("\nFinal Result:")
for key, value in result.items():
    print(f"{key}: {value}")

save_response_to_txt(result)

print("\n✅ Response saved to ticket_response.txt")
