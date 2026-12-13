import html
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from scipy.special import softmax

import features  # noqa: F401  (the saved model refers to functions in this file)

LAB = {
    "gpt-5.5": "OpenAI", "gpt-5.6-luna": "OpenAI", "gpt-5.6-sol": "OpenAI",
    "gpt-5.6-terra": "OpenAI", "gpt-6-astra": "OpenAI",
    "gemini-3.1-pro-preview": "Google", "gemini-3.6-flash": "Google",
    "gemini-3.7-flash": "Google", "gemini-3.8-flash": "Google",
    "claude-fable-5": "Anthropic", "claude-opus-4-6": "Anthropic",
    "claude-opus-4-8": "Anthropic", "claude-opus-5": "Anthropic",
    "claude-sonnet-5": "Anthropic",
    "qwen3.8-max": "Qwen", "glm-5.3": "ZAI", "glm-5.3-flash": "ZAI",
    "kimi-k3": "Moonshot AI",
}

EXAMPLE = (
    "The sky looks blue because of how sunlight interacts with the atmosphere. "
    "Sunlight contains every colour; however, shorter wavelengths such as blue scatter far "
    "more strongly than longer ones like red. That’s why we see blue overhead during the day. "
    "At sunset the story changes: the light travels through much more air, most of the blue "
    "is scattered away, and what reaches our eyes is mostly orange and red."
)

st.set_page_config(page_title="Who wrote this paragraph?", layout="centered")

st.markdown(
    """
<style>
#MainMenu, footer, header {visibility: hidden;}
.block-container {max-width: 720px; padding-top: 3rem; padding-bottom: 4rem;}
h1.title {font-family: Georgia, 'Times New Roman', serif; font-weight: 400;
          font-size: 2.3rem; margin: 0 0 .4rem 0; color: inherit !important;}
p.lede {color: inherit !important; opacity: .75; font-size: 1.02rem; line-height: 1.55;
        margin: 0 0 1.6rem 0;}
.kicker {text-transform: uppercase; letter-spacing: .08em; font-size: .72rem;
         color: inherit !important; opacity: .6; margin: 2rem 0 .2rem 0;}
.lab-name {font-family: Georgia, 'Times New Roman', serif; font-size: 2.2rem; line-height: 1.15;
           color: inherit !important; margin: 0;}
.lab-note {color: inherit !important; opacity: .75; font-size: .92rem; margin: .2rem 0 1rem 0;}
.row {margin: .7rem 0;}
.row-top {display: flex; align-items: baseline; gap: .6rem; font-size: .95rem;
          color: inherit !important;}
.row-top .name {flex: 1;}
.mono {font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', monospace; font-size: .88rem;}
.tag {color: inherit !important; opacity: .6; font-size: .8rem;}
.pct {color: inherit !important; font-variant-numeric: tabular-nums; min-width: 2.6rem;
      text-align: right;}
.track {background: rgba(128, 128, 128, .28); height: 5px; border-radius: 3px; margin-top: .3rem;}
.fill {background: #d0693c; height: 5px; border-radius: 3px;}
.fine {color: inherit !important; opacity: .6; font-size: .82rem; line-height: 1.5;
       margin-top: 2.5rem;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    bundle = joblib.load(Path(__file__).resolve().parent / "model.joblib")
    return bundle["model"], np.array(bundle["classes"])


def load_example():
    st.session_state["text"] = EXAMPLE


def bar_row(name, tag, value, mono):
    pct = value * 100
    cls = "name mono" if mono else "name"
    return (
        f'<div class="row"><div class="row-top"><span class="{cls}">{html.escape(name)}</span>'
        f'<span class="tag">{html.escape(tag)}</span><span class="pct">{pct:.0f}%</span></div>'
        f'<div class="track"><div class="fill" style="width:{pct:.1f}%"></div></div></div>'
    )


model, classes = load_model()

st.markdown('<h1 class="title">Who wrote this paragraph?</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="lede">A stylometric classifier trained on 2,699 passages from 18 language models. '
    "Paste a paragraph and see whose writing habits it resembles most.</p>",
    unsafe_allow_html=True,
)

if "text" not in st.session_state:
    st.session_state["text"] = ""

text = st.text_area(
    "Paragraph",
    key="text",
    height=200,
    placeholder="Paste a paragraph here, roughly 40 to 250 words.",
    label_visibility="collapsed",
)

left, right = st.columns([1, 1])
with left:
    run = st.button("Analyse", type="primary")
with right:
    st.button("Load an example", on_click=load_example)

if run:
    n_words = len(text.split())
    if n_words == 0:
        st.warning("Paste some text first.")
    else:
        if n_words < 30 or n_words > 300:
            st.info(
                f"This text is {n_words} words long. The model was trained on passages of about "
                "40 to 250 words, so the result is less reliable."
            )

        scores = model.decision_function([text])[0]
        probs = softmax(scores * 5)

        lab_probs = {}
        for c, p in zip(classes, probs):
            lab = LAB.get(c, "Other")
            lab_probs[lab] = lab_probs.get(lab, 0.0) + float(p)
        ranked_labs = sorted(lab_probs.items(), key=lambda kv: kv[1], reverse=True)
        best_lab, best_p = ranked_labs[0]

        st.markdown('<div class="kicker">Closest lab</div>', unsafe_allow_html=True)
        st.markdown(f'<p class="lab-name">{html.escape(best_lab)}</p>', unsafe_allow_html=True)
        st.markdown(
            f'<p class="lab-note">{best_p * 100:.0f}% of the relative score, '
            "spread across its models.</p>",
            unsafe_allow_html=True,
        )
        st.markdown("".join(bar_row(l, "", p, False) for l, p in ranked_labs), unsafe_allow_html=True)

        st.markdown('<div class="kicker">Closest models</div>', unsafe_allow_html=True)
        top = np.argsort(probs)[::-1][:5]
        st.markdown(
            "".join(bar_row(classes[i], LAB.get(classes[i], "Other"), float(probs[i]), True) for i in top),
            unsafe_allow_html=True,
        )

st.markdown(
    '<p class="fine">Scores are relative, not probabilities. On held-out prompts the underlying model '
    "reaches a balanced accuracy of about 0.37 across 18 classes (chance is 0.06), and it is much better "
    "at naming the lab than the exact version. Text from other models, from people, or on unfamiliar "
    "topics can be misjudged, so treat the output as a hint.</p>",
    unsafe_allow_html=True,
)