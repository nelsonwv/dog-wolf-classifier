#!/usr/bin/env python3
"""
Woof or Wolf? — AI-powered wildlife identification Dash app.
Run with: python app.py
"""
import base64
import io
import os
import random

import numpy as np
import plotly.graph_objects as go
import tensorflow as tf
from dash import Dash, Input, Output, dcc, html
from PIL import Image

MODEL_PATH = os.path.join(os.path.dirname(__file__), "dog_wolf_clf.keras")
IMG_SIZE = 256

LABELS = {0: ("Dog", "🐶"), 1: ("Wolf", "🐺")}

WOLF_FACTS = [
    "Wolves can travel up to 50 km in a single day patrolling their territory.",
    "A wolf pack's territory can span 200–1,000 km².",
    "Wolves were reintroduced to Sweden in the 1980s after being hunted to near extinction.",
    "The grey wolf is classified as Least Concern globally, but Vulnerable in Scandinavia.",
    "Wolves communicate through howling, which can be heard up to 10 km away.",
    "A wolf's bite force is nearly twice that of a large domestic dog.",
]

DOG_FACTS = [
    "Dogs were domesticated from wolves approximately 15,000 years ago.",
    "Dogs and wolves share 99.9% of their DNA.",
    "Despite their shared ancestry, dogs have evolved a unique ability to read human facial expressions.",
    "There are over 340 recognised dog breeds worldwide.",
    "A dog's sense of smell is 10,000–100,000 times more sensitive than a human's.",
]

# ── Colours (clean conservation-org aesthetic) ────────────────────────────────
PAGE_BG     = "#f5f2eb"   # warm off-white
CARD_WHITE  = "#ffffff"
HEADER_BG   = "#1a3828"   # deep forest green
PRIMARY     = "#2d6a4f"   # forest green
ACCENT      = "#3d8b5e"
TEXT_DARK   = "#1c2b1e"
TEXT_MID    = "#4a6350"
TEXT_LIGHT  = "#7a9480"
BORDER      = "#dce8dc"
TINT        = "#edf5ef"   # light green wash for callouts
WOLF_BLUE   = "#3b6e8a"
DOG_AMBER   = "#a06820"

model = tf.keras.models.load_model(MODEL_PATH)
app = Dash(__name__, title="Woof or Wolf?")

# ── Sample images (encoded once at startup) ───────────────────────────────────
_BASE_DIR = os.path.dirname(__file__)

def _encode(rel_path):
    ext = os.path.splitext(rel_path)[1].lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    with open(os.path.join(_BASE_DIR, rel_path), "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"data:image/{mime};base64,{data}"

SAMPLES = [
    {"label": "Dog",   "hint": "Clear example",  "path": "data/dog/pexels-photo-7210723.jpeg"},
    {"label": "Wolf",  "hint": "Clear example",  "path": "data/wolf/Gray-wolf.jpg"},
    {"label": "Husky", "hint": "Tricky one 👀",  "path": "data/wolf/free-photo-of-a-close-up-of-a-husky-dog-with-blue-eyes (1).jpeg"},
]
SAMPLE_CONTENTS = [_encode(s["path"]) for s in SAMPLES]


# ── Component helpers ─────────────────────────────────────────────────────────

def page_wrap(children):
    """Centred content column."""
    return html.Div(
        style={"maxWidth": "880px", "margin": "0 auto", "padding": "52px 28px 72px"},
        children=children,
    )


def serif_heading(text, size="1.9rem", color=TEXT_DARK, margin_bottom="6px"):
    return html.H2(
        text,
        style={
            "fontFamily": "Georgia, 'Times New Roman', serif",
            "color": color,
            "fontSize": size,
            "fontWeight": "normal",
            "margin": f"0 0 {margin_bottom}",
            "letterSpacing": "-0.2px",
            "lineHeight": "1.25",
        },
    )


def divider():
    return html.Hr(style={"border": "none", "borderTop": f"2px solid {BORDER}", "margin": "32px 0"})


def white_card(children, extra=None):
    style = {
        "backgroundColor": CARD_WHITE,
        "borderRadius": "8px",
        "border": f"1px solid {BORDER}",
        "padding": "28px 32px",
        "boxShadow": "0 2px 12px rgba(0,0,0,0.05)",
    }
    if extra:
        style.update(extra)
    return html.Div(style=style, children=children)


def metric_card(label, value, description):
    return html.Div(
        style={
            "backgroundColor": CARD_WHITE,
            "borderRadius": "8px",
            "border": f"1px solid {BORDER}",
            "borderTop": f"4px solid {PRIMARY}",
            "padding": "28px 24px",
            "textAlign": "center",
            "boxShadow": "0 2px 10px rgba(0,0,0,0.05)",
        },
        children=[
            html.Div(value, style={
                "color": PRIMARY,
                "fontSize": "2.6rem",
                "fontWeight": "700",
                "fontFamily": "Georgia, serif",
                "lineHeight": "1",
            }),
            html.Div(label, style={
                "color": TEXT_DARK,
                "fontSize": "0.95rem",
                "fontWeight": "600",
                "margin": "10px 0 8px",
                "textTransform": "uppercase",
                "letterSpacing": "0.05em",
                "fontSize": "0.8rem",
            }),
            html.Div(description, style={
                "color": TEXT_LIGHT,
                "fontSize": "0.83rem",
                "lineHeight": "1.5",
            }),
        ],
    )


def challenge_item(text):
    return html.Div(
        style={
            "backgroundColor": CARD_WHITE,
            "borderRadius": "8px",
            "border": f"1px solid {BORDER}",
            "borderLeft": "4px solid #c9822a",
            "padding": "16px 20px",
            "display": "flex",
            "alignItems": "flex-start",
            "gap": "12px",
        },
        children=[
            html.Span("⚠", style={"color": "#c9822a", "fontSize": "1rem", "flexShrink": "0", "marginTop": "2px"}),
            html.P(text, style={"color": TEXT_DARK, "margin": 0, "lineHeight": "1.65", "fontSize": "0.92rem"}),
        ],
    )


def roadmap_card(title, icon, items):
    return html.Div(
        style={
            "backgroundColor": CARD_WHITE,
            "borderRadius": "8px",
            "border": f"1px solid {BORDER}",
            "padding": "24px",
            "boxShadow": "0 2px 10px rgba(0,0,0,0.04)",
        },
        children=[
            html.Div(
                style={"display": "flex", "alignItems": "center", "gap": "10px", "marginBottom": "16px"},
                children=[
                    html.Span(icon, style={"fontSize": "2rem"}),
                    html.H3(title, style={
                        "color": TEXT_DARK,
                        "margin": 0,
                        "fontSize": "1.15rem",
                        "fontWeight": "700",
                        "fontFamily": "Georgia, serif",
                        "textTransform": "uppercase",
                        "letterSpacing": "0.04em",
                    }),
                ],
            ),
            html.Ul(
                style={"margin": 0, "paddingLeft": "18px"},
                children=[
                    html.Li(item, style={
                        "color": TEXT_MID,
                        "fontSize": "0.97rem",
                        "lineHeight": "1.7",
                        "marginBottom": "10px",
                    })
                    for item in items
                ],
            ),
        ],
    )


# ── Tab content builders ──────────────────────────────────────────────────────

def tab_problem():
    return page_wrap([
        serif_heading("The Conservation Challenge", size="2.1rem", margin_bottom="10px"),
        html.P(
            "AI-powered wildlife identification for Scandinavian conservation",
            style={"color": TEXT_LIGHT, "fontSize": "1rem", "margin": "0 0 32px"},
        ),
        divider(),
        white_card([
            html.P(
                "Sweden's wolf population was driven to extinction by the 1960s through centuries of "
                "hunting. A natural recolonization began in the early 1980s from a founding pair, and "
                "the population has grown to approximately 355 wolves in Sweden and 400 across "
                "Scandinavia as of the latest winter inventory (2024/2025), according to the ",
                style={"color": TEXT_DARK, "lineHeight": "1.85", "margin": "0 0 18px", "fontSize": "1rem", "display": "inline"},
            ),
            html.A(
                "Scandinavian Wolf Research Project Skandulv",
                href="https://www.naturvardsverket.se/en/om-miljoarbetet/forskning/viltforskning/research-on-large-carnivores/skandulv-ecology-and-management-of-the-scandinavian-wolf/",
                target="_blank",
                style={"color": PRIMARY, "textDecoration": "underline", "fontSize": "1rem"},
            ),
            html.Span(".", style={"color": TEXT_DARK, "fontSize": "1rem"}),
            html.P(
                "As wolves reclaim forested areas of south-central Sweden, conflicts with livestock "
                "farmers are increasing. Fast, accessible tools to identify wolf sightings from camera "
                "trap images can help conservationists monitor populations and help farmers take "
                "preventive action before losses occur.",
                style={"color": TEXT_DARK, "lineHeight": "1.85", "margin": "18px 0 0", "fontSize": "1rem"},
            ),
        ], extra={"marginBottom": "28px", "borderLeft": f"5px solid {PRIMARY}"}),

        html.Div(
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr", "gap": "16px", "marginTop": "12px"},
            children=[
                html.Div(style={
                    "backgroundColor": TINT,
                    "borderRadius": "8px",
                    "padding": "24px 20px",
                    "textAlign": "center",
                }, children=[
                    html.Div("400+", style={"color": PRIMARY, "fontSize": "2rem", "fontWeight": "700", "fontFamily": "Georgia, serif"}),
                    html.Div("wolves in Sweden today", style={"color": TEXT_MID, "fontSize": "0.85rem", "marginTop": "6px"}),
                ]),
                html.Div(style={
                    "backgroundColor": TINT,
                    "borderRadius": "8px",
                    "padding": "24px 20px",
                    "textAlign": "center",
                }, children=[
                    html.Div("1980s", style={"color": PRIMARY, "fontSize": "2rem", "fontWeight": "700", "fontFamily": "Georgia, serif"}),
                    html.Div("near extinction in Scandinavia", style={"color": TEXT_MID, "fontSize": "0.85rem", "marginTop": "6px"}),
                ]),
                html.Div(style={
                    "backgroundColor": TINT,
                    "borderRadius": "8px",
                    "padding": "24px 20px",
                    "textAlign": "center",
                }, children=[
                    html.Div("↑ rising", style={"color": PRIMARY, "fontSize": "2rem", "fontWeight": "700", "fontFamily": "Georgia, serif"}),
                    html.Div("livestock conflicts reported", style={"color": TEXT_MID, "fontSize": "0.85rem", "marginTop": "6px"}),
                ]),
            ],
        ),

        divider(),
        html.Blockquote(
            "\"This project started as a binary classifier — but the real opportunity is a full "
            "wildlife monitoring pipeline that puts AI in the hands of farmers and conservationists "
            "across Scandinavia.\"",
            style={
                "color": PRIMARY,
                "fontFamily": "Georgia, serif",
                "fontSize": "1.15rem",
                "fontStyle": "italic",
                "lineHeight": "1.75",
                "borderLeft": f"4px solid {PRIMARY}",
                "paddingLeft": "24px",
                "margin": "0",
            },
        ),
    ])


def tab_try_it():
    return page_wrap([
        serif_heading("Try the Classifier", size="2.1rem", margin_bottom="10px"),
        html.P(
            "Upload a photo of a dog or wolf — the model will identify it and show its confidence.",
            style={"color": TEXT_LIGHT, "fontSize": "1rem", "margin": "0 0 32px"},
        ),
        divider(),
        white_card([
            dcc.Upload(
                id="upload-image",
                children=html.Div([
                    html.Div("📷", style={"fontSize": "2.2rem", "marginBottom": "10px"}),
                    html.Div([
                        html.Span("Drag & drop an image, or ", style={"color": TEXT_MID}),
                        html.Span("choose a file", style={
                            "color": PRIMARY,
                            "fontWeight": "600",
                            "cursor": "pointer",
                            "textDecoration": "underline",
                        }),
                    ]),
                    html.Div(
                        "JPG, JPEG or PNG",
                        style={"color": TEXT_LIGHT, "fontSize": "0.82rem", "marginTop": "8px"},
                    ),
                ]),
                style={
                    "border": f"2px dashed {BORDER}",
                    "borderRadius": "8px",
                    "padding": "44px 20px",
                    "textAlign": "center",
                    "cursor": "pointer",
                    "backgroundColor": PAGE_BG,
                    "transition": "border-color 0.2s",
                },
                accept="image/*",
            ),

        ], extra={"marginBottom": "28px"}),
        html.Div(id="results"),
    ])


def tab_performance():
    return page_wrap([
        serif_heading("Model Performance", size="2.1rem", margin_bottom="10px"),
        html.P(
            "Evaluated on a held-out 20% test set after 20 training epochs.",
            style={"color": TEXT_LIGHT, "fontSize": "1rem", "margin": "0 0 32px"},
        ),
        divider(),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "repeat(3, 1fr)", "gap": "20px", "marginBottom": "16px"},
            children=[
                metric_card("Precision", "90.7%", "Of all wolf predictions, 90.7% were actually wolves"),
                metric_card("Recall", "93.9%", "Of all actual wolves, 93.9% were correctly identified"),
                metric_card("Accuracy", "93.2%", "Overall correct predictions across both classes"),
            ],
        ),
        html.P(
            "The slight gap between precision and recall reflects the class imbalance in the training data — "
            "578 dog images vs. 462 wolf images.",
            style={"color": TEXT_LIGHT, "fontSize": "0.87rem", "margin": "0 0 32px", "fontStyle": "italic"},
        ),
        white_card([
            serif_heading("About the Model", size="1.3rem", margin_bottom="14px"),
            html.P(
                "A custom CNN trained from scratch on 1,040 labeled images (578 dogs, 462 wolves). "
                "Three convolutional blocks (16 → 32 → 64 filters) with max pooling, followed by a "
                "fully-connected layer with 50% dropout and a sigmoid output. Images are resized to "
                "256×256 and normalised to [0, 1]. Split: 60% train / 20% validation / 20% test.",
                style={"color": TEXT_MID, "lineHeight": "1.75", "margin": 0, "fontSize": "0.94rem"},
            ),
        ]),
    ])


def tab_next():
    return page_wrap([
        serif_heading("What's Next", size="2.1rem", margin_bottom="10px"),
        html.P(
            "Known limitations and a roadmap for turning this into a production-grade system.",
            style={"color": TEXT_LIGHT, "fontSize": "1rem", "margin": "0 0 32px"},
        ),
        divider(),
        serif_heading("Current Challenges", size="1.3rem", margin_bottom="20px"),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "14px", "marginBottom": "40px"},
            children=[
                challenge_item("Visual similarity between wolf-dog hybrids and purebred wolves"),
                challenge_item("Dataset size limitations — more diverse images would improve robustness"),
                challenge_item("Model trained on clean photography — may struggle with low-quality camera trap images in the real world"),
                challenge_item("Class imbalance between dog and wolf images"),
            ],
        ),
        divider(),
        serif_heading("Roadmap", size="1.3rem", margin_bottom="20px"),
        html.Div(
            style={"display": "grid", "gridTemplateColumns": "repeat(3, 1fr)", "gap": "20px"},
            children=[
                roadmap_card("Short Term", "🌱", [
                    "Train on actual camera trap images — real-world conditions include low light, motion blur, and partial visibility",
                    "Expand dataset to 2,000+ images per class for better generalization",
                    "Add wolf-dog hybrid as a third class",
                ]),
                roadmap_card("Medium Term", "🔭", [
                    "Integrate with camera trap hardware for automatic real-time classification",
                    "SMS alert system to notify farmers when a wolf is detected near livestock",
                    "Geographic tagging to plot sightings on a map over time",
                ]),
                roadmap_card("Long Term", "🚀", [
                    "Expand to classify multiple Scandinavian predators — lynx, bear, wolverine",
                    "Publish the model weights and dataset openly so other wildlife researchers can fine-tune it for their own regions",
                    "Transfer learning (ResNet or EfficientNet) on a much larger dataset",
                ]),
            ],
        ),
    ])


# ── Tab bar styling ───────────────────────────────────────────────────────────
TAB_STYLE = {
    "backgroundColor": CARD_WHITE,
    "color": TEXT_MID,
    "border": "none",
    "borderBottom": "3px solid transparent",
    "padding": "16px 28px",
    "fontFamily": "'Segoe UI', system-ui, sans-serif",
    "fontSize": "0.92rem",
    "fontWeight": "500",
    "letterSpacing": "0.01em",
}

TAB_SELECTED = {
    **TAB_STYLE,
    "color": PRIMARY,
    "fontWeight": "700",
    "borderBottom": f"3px solid {PRIMARY}",
    "backgroundColor": CARD_WHITE,
}

# ── Layout ────────────────────────────────────────────────────────────────────
app.layout = html.Div(
    style={"backgroundColor": PAGE_BG, "minHeight": "100vh", "fontFamily": "'Segoe UI', system-ui, sans-serif"},
    children=[

        # ── Header ───────────────────────────────────────────────────────────
        html.Div(
            style={
                "backgroundColor": HEADER_BG,
                "padding": "28px 40px 22px",
                "borderBottom": f"3px solid {ACCENT}",
            },
            children=[
                html.H1(
                    "Woof or Wolf?",
                    style={
                        "color": "#ffffff",
                        "margin": 0,
                        "fontSize": "3rem",
                        "fontFamily": "Georgia, 'Times New Roman', serif",
                        "fontWeight": "normal",
                        "letterSpacing": "-0.5px",
                    },
                ),
                html.P(
                    "AI-powered wildlife identification for Scandinavian conservation",
                    style={
                        "color": "#a8c8b0",
                        "margin": "6px 0 0",
                        "fontSize": "0.92rem",
                        "letterSpacing": "0.02em",
                    },
                ),
            ],
        ),

        # ── Tabs ──────────────────────────────────────────────────────────────
        dcc.Tabs(
            value="problem",
            colors={"border": BORDER, "primary": PRIMARY, "background": CARD_WHITE},
            style={"borderBottom": f"1px solid {BORDER}"},
            children=[
                dcc.Tab(
                    label="The Problem",
                    value="problem",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED,
                    children=tab_problem(),
                ),
                dcc.Tab(
                    label="Try It",
                    value="try-it",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED,
                    children=tab_try_it(),
                ),
                dcc.Tab(
                    label="Model Performance",
                    value="performance",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED,
                    children=tab_performance(),
                ),
                dcc.Tab(
                    label="What's Next",
                    value="next",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED,
                    children=tab_next(),
                ),
            ],
        ),
    ],
)


# ── Classify ─────────────────────────────────────────────────────────────────
@app.callback(
    Output("results", "children"),
    Input("upload-image", "contents"),
    prevent_initial_call=True,
)
def classify_image(upload_contents):
    contents = upload_contents
    if contents is None:
        return None

    _, content_string = contents.split(",", 1)
    img_bytes = base64.b64decode(content_string)

    try:
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return html.P("Could not read image.", style={"color": "#b00"})

    # Preprocess
    arr = np.array(img.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)

    # Predict  (sigmoid → wolf probability; 0 = dog, 1 = wolf)
    wolf_prob = float(model.predict(arr, verbose=0)[0][0])
    dog_prob = 1.0 - wolf_prob
    predicted_idx = 1 if wolf_prob >= 0.5 else 0
    label, emoji = LABELS[predicted_idx]
    confidence = wolf_prob if predicted_idx == 1 else dog_prob
    accent = WOLF_BLUE if predicted_idx == 1 else DOG_AMBER

    facts_pool = WOLF_FACTS if predicted_idx == 1 else DOG_FACTS
    facts = random.sample(facts_pool, min(3, len(facts_pool)))

    # ── Bar chart ─────────────────────────────────────────────────────────────
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["Dog 🐶", "Wolf 🐺"],
        y=[dog_prob * 100, wolf_prob * 100],
        marker_color=[DOG_AMBER, WOLF_BLUE],
        text=[f"{dog_prob * 100:.1f}%", f"{wolf_prob * 100:.1f}%"],
        textposition="outside",
        textfont=dict(color=TEXT_DARK, size=13, family="Georgia, serif"),
    ))
    fig.update_layout(
        plot_bgcolor=CARD_WHITE,
        paper_bgcolor=CARD_WHITE,
        font_color=TEXT_DARK,
        yaxis=dict(
            title=dict(text="Probability (%)", font=dict(color=TEXT_MID, size=12)),
            range=[0, 118],
            gridcolor=BORDER,
            tickfont=dict(color=TEXT_MID, size=11),
        ),
        xaxis=dict(tickfont=dict(color=TEXT_DARK, size=14, family="Georgia, serif")),
        margin=dict(t=16, b=16, l=48, r=16),
        showlegend=False,
    )

    return html.Div([

        # ── Prediction + chart ────────────────────────────────────────────────
        white_card([
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "36px", "alignItems": "start"},
                children=[
                    html.Div([
                        html.Img(src=contents, style={
                            "width": "100%",
                            "borderRadius": "6px",
                            "objectFit": "cover",
                            "maxHeight": "270px",
                            "display": "block",
                            "border": f"1px solid {BORDER}",
                        }),
                        html.Div(
                            style={
                                "marginTop": "18px",
                                "textAlign": "center",
                                "backgroundColor": TINT,
                                "borderRadius": "8px",
                                "padding": "18px 20px",
                                "border": f"2px solid {accent}",
                            },
                            children=[
                                html.Div(emoji, style={"fontSize": "2.8rem"}),
                                html.Div(label, style={
                                    "color": accent,
                                    "fontFamily": "Georgia, serif",
                                    "fontSize": "1.6rem",
                                    "fontWeight": "bold",
                                    "margin": "8px 0 4px",
                                }),
                                html.Div(
                                    f"Confidence: {confidence * 100:.1f}%",
                                    style={"color": TEXT_MID, "fontSize": "0.92rem"},
                                ),
                            ],
                        ),
                    ]),

                    html.Div([
                        html.H3("Class Probabilities", style={
                            "color": TEXT_DARK,
                            "fontFamily": "Georgia, serif",
                            "fontWeight": "normal",
                            "fontSize": "1.1rem",
                            "marginTop": 0,
                            "marginBottom": "12px",
                        }),
                        dcc.Graph(figure=fig, config={"displayModeBar": False}, style={"height": "300px"}),
                    ]),
                ],
            ),
        ], extra={"marginBottom": "20px"}),

        # ── Fun facts ─────────────────────────────────────────────────────────
        white_card([
            html.Div(style={"marginBottom": "20px"}, children=[
                serif_heading(
                    f"Did you know? — {'Wolf' if predicted_idx == 1 else 'Dog'} facts",
                    size="1.2rem",
                    color=PRIMARY,
                    margin_bottom="0",
                ),
            ]),
            html.Div(
                style={"display": "flex", "flexDirection": "column", "gap": "12px"},
                children=[
                    html.Div(
                        style={
                            "display": "flex",
                            "alignItems": "flex-start",
                            "gap": "14px",
                            "backgroundColor": PAGE_BG,
                            "borderRadius": "6px",
                            "padding": "14px 16px",
                            "border": f"1px solid {BORDER}",
                        },
                        children=[
                            html.Span("🐺" if predicted_idx == 1 else "🐶",
                                      style={"fontSize": "1.1rem", "flexShrink": "0", "lineHeight": "1.65"}),
                            html.P(fact, style={
                                "color": TEXT_DARK,
                                "margin": 0,
                                "lineHeight": "1.65",
                                "fontSize": "0.93rem",
                            }),
                        ],
                    )
                    for fact in facts
                ],
            ),
        ]),
    ])


if __name__ == "__main__":
    app.run(debug=True)
