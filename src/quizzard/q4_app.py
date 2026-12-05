"""Gradio skeleton for the Q3 immutable validation-only pilot.

Q4 is deliberately NOT a final capstone release or a student-support system.
No real learner identifiers, user-uploaded model files or dataset reads.
"""

from __future__ import annotations

import os
import sys

from quizzard.q4_serving import ModelStartupError, PilotService, load_pilot


def build_app(service: PilotService):
    """Create the UI without starting a server; handy for unit tests."""
    import gradio as gr

    with gr.Blocks(title="EvenHub Quizzard | Academic Pilot") as demo:
        gr.Markdown("# EvenHub Quizzard · Learning Performance Prototype")
        gr.Markdown(
            "**Validation-only pilot (`" + service.version + "`)**. "
            "Estimates the chance that an upcoming mathematics response "
            "will be incorrect or request help. "
            "Uses skill, answer type and tutor mode only. "
            "No student name, student ID or answer history is collected."
        )
        with gr.Row():
            skill = gr.Dropdown(
                choices=list(service.categories["skill"]),
                value=None,
                label="Mathematics skill",
                info="Select a skill included in the training data",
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
        submit = gr.Button("Estimate first-attempt support risk", variant="primary")
        risk_percent = gr.Textbox(
            label="Estimated probability of incorrect / help response",
            interactive=False,
        )
        decision = gr.Textbox(
            label="Pilot decision-support message", lines=3, interactive=False
        )
        submit.click(
            fn=service.safe_predict,
            inputs=[skill, answer_type, tutor_mode],
            outputs=[risk_percent, decision],
        )
        gr.Markdown(
            "**Important:** Prediction is not an assessment of ability or "
            "a recommendation to automatically label a learner. "
            "Historical ASSISTments data do not validate educational interventions. "
            "The Q3 held-out test set has **not** been evaluated."
        )
    return demo


def main(environ=None):
    """Run locally only; Imah can adapt approved later versions for hosting."""
    env = os.environ if environ is None else environ
    root = env.get("QUIZZARD_MODEL_ROOT", "registry")
    version = env.get("QUIZZARD_MODEL_VERSION", "v0001")
    host = env.get("QUIZZARD_HOST", "127.0.0.1")
    try:
        port = int(env.get("QUIZZARD_PORT", "7860"))
        if not (1 <= port <= 65535):
            raise ValueError("port out of range")
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("Q4 only permits local host 127.0.0.1 or localhost")
        service = load_pilot(root, version)
        demo = build_app(service)
    except (ModelStartupError, ValueError, OSError, ImportError) as exc:
        print(f"STARTUP ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"STARTUP CHECKS PASSED | version={version} | root={root} | "
        f"requested_url=http://{host}:{port}",
        flush=True,
    )
    print("Verify Gradio's 'Running on local URL' line to confirm the server is live.")
    # Do not enable an internet tunnel for sponsor-linked academic work.
    try:
        demo.launch(
            server_name=host, server_port=port, share=False, show_error=False
        )
    except OSError as exc:
        print(
            f"STARTUP ERROR: Local Gradio server could not start on "
            f"{host}:{port}: {exc}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
