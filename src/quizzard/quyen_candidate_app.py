"""Local-only Gradio demo of the frozen validation-only MLP candidate."""

from __future__ import annotations

import os
import sys

from quizzard.quyen_candidate_serving import CandidateService, load_candidate
from quizzard.q4_serving import ModelStartupError


def build_app(service: CandidateService):
    import gradio as gr

    with gr.Blocks(title="EvenHub Quizzard | PyTorch Candidate") as demo:
        gr.Markdown("# EvenHub Quizzard | PyTorch candidate")
        gr.Markdown(
            "**Validation-only demonstration**. Predict P(correct=0): "
            "incorrect first attempt or help request. The three question-context "
            "inputs do not represent student mastery. No learner IDs are collected."
        )
        with gr.Row():
            skill = gr.Dropdown(
                choices=list(service.categories["skill"]),
                value=None,
                label="Mathematics skill",
                filterable=True,
                allow_custom_value=False,
            )
            answer_type = gr.Dropdown(
                choices=list(service.categories["answer_type"]),
                value=None,
                label="Answer format",
                allow_custom_value=False,
            )
            tutor_mode = gr.Dropdown(
                choices=list(service.categories["tutor_mode"]),
                value=None,
                label="Session mode",
                allow_custom_value=False,
            )
        go = gr.Button("Estimate incorrect / help response probability")
        probability = gr.Textbox(label="Estimated risk probability", interactive=False)
        note = gr.Textbox(label="Decision-support note", interactive=False)
        go.click(
            fn=service.safe_predict,
            inputs=[skill, answer_type, tutor_mode],
            outputs=[probability, note],
        )
        gr.Markdown(
            "**Not yet released as v0002.** No held-out test evaluation "
            "or educational intervention validation has occurred."
        )
    return demo


def main(environ=None):
    env = os.environ if environ is None else environ
    path = env.get("QUIZZARD_CANDIDATE_PATH", "artifacts/quyen_mlp_candidate_seed11")
    host = env.get("QUIZZARD_HOST", "127.0.0.1")
    try:
        port = int(env.get("QUIZZARD_PORT", "7861"))
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("Only local host 127.0.0.1 or localhost is permitted")
        if not 1 <= port <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        service = load_candidate(path)
        app = build_app(service)
    except (ModelStartupError, ValueError, OSError, ImportError) as exc:
        print(f"STARTUP ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"CANDIDATE STARTUP CHECKS PASSED | model={service.candidate} | "
        f"requested_url=http://{host}:{port}",
        flush=True,
    )
    try:
        app.launch(server_name=host, server_port=port, share=True, show_error=False)
    except OSError as exc:
        print(f"STARTUP ERROR: Could not bind local port: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
