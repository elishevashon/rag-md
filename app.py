"""Gradio chat interface."""
import gradio as gr

from workflow import RagWorkflow, build_retriever

retriever = build_retriever()


async def chat(message, history):
    result = await RagWorkflow(retriever, timeout=180).run(question=message)
    text = result["answer"] + f"\n\n**Route:** {result['route']}"
    if result["sources"]:
        text += "\n\n**Sources:**\n" + "\n".join(f"- {s}" for s in result["sources"])
    return text


demo = gr.ChatInterface(fn=chat, title="Ask the coding tools' docs")

if __name__ == "__main__":
    demo.launch()