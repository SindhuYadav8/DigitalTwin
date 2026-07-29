from agent import AIAgent
import gradio as gr

class DhruviAgentApp:
    def __init__(self):
        self.ai_agent = AIAgent()

    def deploy(self):
        iface = gr.Interface(
            fn=self.ai_agent.run_agent,
            inputs=gr.Textbox(
                label="Ask the AI Agent",
                placeholder="Ask me anything about the profile, search the web, or check weather...",
                lines=2
            ),
            outputs=gr.Textbox(
                label="AI Agent Response",
                lines=10
            ),
            title="AI Agent with Web & Biodata Access",
            description="""
This AI Agent can:

• Answer questions about the Agent using their profile.
• Search the Web.
• Provide Weather Updates.
""",
            examples=[
                ["What are your hobbies?"],
                ["Who is your favorite actor?"],
                ["What movies do you like?"],
                ["What food do you like?"],
                ["What is your favorite color?"],
                ["Which temples do you like to visit?"],
                ["What makes you happy?"],
                ["Who are you?"],
                ["What is the weather in Hyderabad?"],
                ["Latest AI news"]
            ]
        )
        iface.launch()

if __name__ == "__main__":
    app = DhruviAgentApp()
    app.deploy()