# ==========================================================
# PYROGUARD
# AI-POWERED REAL-TIME FOREST FIRE DETECTION
# AND EMERGENCY RESPONSE SYSTEM
#
# Version 1 - Custom CNN
#
# Dashboard only
#
# Webcam Detection:
# OpenCV + CNN
#
# Emergency Response:
# Alarm + Screenshot + Evacuation AI
# ==========================================================

import os
import re

import streamlit as st


# ==========================================================
# PROJECT CONFIGURATION
# ==========================================================

PROJECT_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results"
)

SCREENSHOTS_DIR = os.path.join(
    PROJECT_ROOT,
    "screenshots"
)

STATUS_FILE = os.path.join(
    PROJECT_ROOT,
    "fire_status.txt"
)

GUIDELINES_FILE = os.path.join(
    PROJECT_ROOT,
    "latest_guidelines.txt"
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="PyroGuard",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# CSS
# ==========================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 46px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .main-subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 25px;
    }

    .info-box {
        padding: 18px;
        border-radius: 12px;
        background-color: #162d44;
        color: white;
        min-height: 150px;
    }

    .guideline-box {
        padding: 28px;
        border-radius: 15px;
        background-color: #351010;
        border: 2px solid #ff2b2b;
        color: white;
        margin-top: 15px;
        margin-bottom: 25px;
    }

    .guideline-title {
        font-size: 26px;
        font-weight: 700;
        margin-bottom: 20px;
    }

    .guideline-section {
        font-size: 20px;
        font-weight: 700;
        margin-top: 20px;
        margin-bottom: 10px;
        color: #ffcccb;
    }

    .guideline-text {
        font-size: 17px;
        line-height: 1.7;
        margin-bottom: 6px;
    }

    .alert-box {
        padding: 20px;
        border-radius: 12px;
        background-color: #5c1111;
        border: 2px solid #ff2020;
        color: white;
        font-size: 22px;
        font-weight: bold;
        text-align: center;
    }

    .safe-box {
        padding: 20px;
        border-radius: 12px;
        background-color: #123b20;
        border: 2px solid #00d26a;
        color: white;
        font-size: 22px;
        font-weight: bold;
        text-align: center;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==========================================================
# HEADER
# ==========================================================

st.markdown(
    '<div class="main-title">🔥 PyroGuard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-subtitle">'
    'AI-Powered Real-Time Forest Fire Detection '
    '& Emergency Response System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.header("🛡️ PyroGuard")

    st.success(
        "CNN Model Ready"
    )

    st.divider()

    st.subheader("Model")

    st.write(
        "Architecture: Custom CNN"
    )

    st.write(
        "Input: 224 × 224 RGB"
    )

    st.write(
        "Classes:"
    )

    st.write(
        "🔥 Fire"
    )

    st.write(
        "🌲 No Fire"
    )

    st.divider()

    st.subheader("Performance")

    st.metric(
        "Test Accuracy",
        "88.74%"
    )

    st.metric(
        "Fire Precision",
        "98.99%"
    )

    st.metric(
        "No-Fire Recall",
        "97.30%"
    )

    st.divider()

    st.caption(
        "Version 1 • Custom CNN"
    )


# ==========================================================
# NAVIGATION
# ==========================================================

live_tab, results_tab, about_tab = st.tabs(
    [
        "🎥 Live Detection",
        "📊 Results",
        "ℹ️ About"
    ]
)


# ==========================================================
# LIVE DETECTION TAB
# ==========================================================

with live_tab:

    st.header(
        "🎥 Real-Time Fire Detection"
    )

    st.info(
        "The webcam detection engine runs separately using "
        "OpenCV and the trained CNN model. This dashboard "
        "displays the emergency response information."
    )

    st.markdown(
        """
        ### 🖥️ Detection Engine

        Start the OpenCV detection engine from the project
        terminal:

        `python src/prediction/live_detection.py`

        The engine performs:

        **Webcam → CNN → Fire Verification → Alarm → "
        Screenshot → Evacuation AI**
        """
    )

    st.divider()


    # ======================================================
    # CURRENT STATUS
    # ======================================================

    st.subheader(
        "🚨 Current Detection Status"
    )


    status = "SYSTEM STANDBY"
    confidence = 0.0
    alarm = "STANDBY"
    ai_status = "WAITING"


    # ------------------------------------------------------
    # READ STATUS FILE
    # ------------------------------------------------------

    if os.path.exists(
        STATUS_FILE
    ):

        try:

            with open(
                STATUS_FILE,
                "r",
                encoding="utf-8"
            ) as file:

                status_data = file.read()

            for line in status_data.splitlines():

                if line.startswith(
                    "STATUS="
                ):

                    status = (
                        line.split(
                            "=",
                            1
                        )[1]
                    )

                elif line.startswith(
                    "CONFIDENCE="
                ):

                    try:

                        confidence = float(
                            line.split(
                                "=",
                                1
                            )[1].replace(
                                "%",
                                ""
                            )
                        )

                    except ValueError:

                        confidence = 0.0

                elif line.startswith(
                    "ALARM="
                ):

                    alarm = (
                        line.split(
                            "=",
                            1
                        )[1]
                    )

                elif line.startswith(
                    "AI="
                ):

                    ai_status = (
                        line.split(
                            "=",
                            1
                        )[1]
                    )

        except Exception:

            pass


    # ======================================================
    # STATUS DISPLAY
    # ======================================================

    if status == "ALERT":

        st.markdown(
            f"""
            <div class="alert-box">

            🔥 FIRE ALERT

            <br><br>

            Confidence: {confidence:.2f}%

            <br><br>

            🔔 Alarm: {alarm}

            <br><br>

            🤖 AI: {ai_status}

            </div>
            """,
            unsafe_allow_html=True
        )

    elif status == "VERIFYING":

        st.warning(
            f"🟠 FIRE VERIFICATION IN PROGRESS\n\n"
            f"Confidence: {confidence:.2f}%"
        )

    else:

        st.markdown(
            f"""
            <div class="safe-box">

            🟢 SYSTEM READY

            <br><br>

            Detection Confidence: {confidence:.2f}%

            <br><br>

            Waiting for fire detection...

            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================================
# EMERGENCY RESPONSE COMPONENTS
# ==========================================================

with live_tab:

    st.divider()

    st.subheader(
        "🚨 Emergency Response Components"
    )

    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.markdown(
            """
            <div class="info-box">

            🔔 <b>Fire Alarm</b>

            <br><br>

            Audible alarm activated after
            confirmed fire detection.

            </div>
            """,
            unsafe_allow_html=True
        )


    with col2:

        st.markdown(
            """
            <div class="info-box">

            ⏱️ <b>Fire Timer</b>

            <br><br>

            Confirms fire persistence before
            triggering emergency response.

            </div>
            """,
            unsafe_allow_html=True
        )


    with col3:

        st.markdown(
            """
            <div class="info-box">

            📸 <b>Evidence Capture</b>

            <br><br>

            Automatically saves visual evidence
            during confirmed fire events.

            </div>
            """,
            unsafe_allow_html=True
        )


    with col4:

        st.markdown(
            """
            <div class="info-box">

            🤖 <b>Evacuation AI</b>

            <br><br>

            Generates practical emergency
            evacuation guidelines.

            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================================
# AI EVACUATION GUIDELINES
# ==========================================================

with live_tab:

    st.divider()

    st.subheader(
        "🤖 AI Emergency Evacuation Guidelines"
    )


    if os.path.exists(
        GUIDELINES_FILE
    ):

        try:

            with open(
                GUIDELINES_FILE,
                "r",
                encoding="utf-8"
            ) as file:

                guidelines = file.read().strip()


            # ------------------------------------------------
            # CLEAN AI OUTPUT
            # ------------------------------------------------

            # Remove markdown code fences
            guidelines = re.sub(
                r"```(?:html|markdown|text)?",
                "",
                guidelines,
                flags=re.IGNORECASE
            )

            guidelines = guidelines.replace(
                "```",
                ""
            )


            # Remove HTML tags
            guidelines = re.sub(
                r"<[^>]+>",
                "",
                guidelines
            )


            # Remove unnecessary whitespace
            guidelines = guidelines.strip()


            # ------------------------------------------------
            # DISPLAY GUIDELINES
            # ------------------------------------------------

            st.markdown(
                '<div class="guideline-box">',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="guideline-title">'
                '🚨 EMERGENCY GUIDANCE'
                '</div>',
                unsafe_allow_html=True
            )


            # ------------------------------------------------
            # DISPLAY EACH LINE CLEANLY
            # ------------------------------------------------

            lines = guidelines.splitlines()


            for line in lines:

                line = line.strip()


                if not line:

                    continue


                # --------------------------------------------
                # Section headings
                # --------------------------------------------

                if re.match(
                    r"^[1-5]\.\s+",
                    line
                ):

                    st.markdown(
                        f"""
                        <div class="guideline-section">
                        {line}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )


                # --------------------------------------------
                # Bullet points
                # --------------------------------------------

                elif line.startswith(
                    "-"
                ):

                    text = line[
                        1:
                    ].strip()

                    st.markdown(
                        f"""
                        <div class="guideline-text">
                        • {text}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )


                # --------------------------------------------
                # Normal text
                # --------------------------------------------

                else:

                    st.markdown(
                        f"""
                        <div class="guideline-text">
                        {line}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )


            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )


        except Exception as error:

            st.error(
                "Unable to display evacuation guidelines."
            )

            st.code(
                str(error)
            )


    else:

        st.info(
            "🤖 Evacuation guidelines will appear here "
            "after a confirmed fire event."
        )


# ==========================================================
# EVIDENCE SECTION
# ==========================================================

with live_tab:

    st.divider()

    st.subheader(
        "📸 Fire Evidence"
    )


    if os.path.exists(
        SCREENSHOTS_DIR
    ):

        screenshots = [

            file

            for file in os.listdir(
                SCREENSHOTS_DIR
            )

            if file.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png"
                )
            )
        ]


        if screenshots:

            screenshots.sort(
                reverse=True
            )


            latest_image = os.path.join(
                SCREENSHOTS_DIR,
                screenshots[0]
            )


            st.image(
                latest_image,
                caption=(
                    f"Latest Fire Evidence: "
                    f"{screenshots[0]}"
                ),
                use_container_width=True
            )


        else:

            st.info(
                "No fire evidence captured yet."
            )


    else:

        st.info(
            "No fire evidence captured yet."
        )

# ==========================================================
# GRAD-CAM HEATMAP SECTION
# ==========================================================

with live_tab:

    st.divider()

    st.subheader(
        "🔥 CNN Grad-CAM Heatmap"
    )

    st.write(
        "The Grad-CAM visualization highlights the regions "
        "of the image that contributed most strongly to "
        "the CNN's fire prediction."
    )


    # ------------------------------------------------------
    # HEATMAP DIRECTORY
    # ------------------------------------------------------

    HEATMAP_DIR = os.path.join(
        PROJECT_ROOT,
        "results",
        "fire_heatmaps"
    )


    # ------------------------------------------------------
    # FIND LATEST HEATMAP
    # ------------------------------------------------------

    if os.path.exists(
        HEATMAP_DIR
    ):

        heatmap_files = [

            file

            for file in os.listdir(
                HEATMAP_DIR
            )

            if file.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png"
                )
            )
        ]


        # --------------------------------------------------
        # DISPLAY LATEST HEATMAP
        # --------------------------------------------------

        if heatmap_files:

            heatmap_files.sort(
                reverse=True
            )

            latest_heatmap = os.path.join(
                HEATMAP_DIR,
                heatmap_files[0]
            )


            st.image(
                latest_heatmap,
                caption=(
                    f"Latest Grad-CAM Heatmap: "
                    f"{heatmap_files[0]}"
                ),
                use_container_width=True
            )


            st.success(
                "🔥 Grad-CAM heatmap generated from "
                "the latest confirmed fire event."
            )


        else:

            st.info(
                "🔥 Grad-CAM heatmap will appear here "
                "after a confirmed fire event."
            )


    else:

        st.info(
            "🔥 Grad-CAM heatmap will appear here "
            "after a confirmed fire event."
        )

# ==========================================================
# RESULTS TAB
# ==========================================================

with results_tab:

    st.header(
        "📊 Model Results"
    )

    st.write(
        "Performance evaluation of the Version 1 Custom CNN."
    )

    st.divider()


    # ======================================================
    # PERFORMANCE METRICS
    # ======================================================

    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "Training Accuracy",
            "92.20%"
        )


    with col2:

        st.metric(
            "Test Accuracy",
            "88.74%"
        )


    with col3:

        st.metric(
            "Fire Precision",
            "98.99%"
        )


    with col4:

        st.metric(
            "No-Fire Recall",
            "97.30%"
        )


    st.divider()


    # ======================================================
    # TRAINING GRAPHS
    # ======================================================

    st.subheader(
        "📈 Training Performance"
    )

    graph_col1, graph_col2 = st.columns(2)


    with graph_col1:

        accuracy_path = os.path.join(
            RESULTS_DIR,
            "accuracy_graph.png"
        )


        if os.path.exists(
            accuracy_path
        ):

            st.image(
                accuracy_path,
                caption="Training & Validation Accuracy",
                use_container_width=True
            )

        else:

            st.warning(
                "Accuracy graph not found."
            )


    with graph_col2:

        loss_path = os.path.join(
            RESULTS_DIR,
            "loss_graph.png"
        )


        if os.path.exists(
            loss_path
        ):

            st.image(
                loss_path,
                caption="Training & Validation Loss",
                use_container_width=True
            )

        else:

            st.warning(
                "Loss graph not found."
            )


    st.divider()


    # ======================================================
    # EVALUATION
    # ======================================================

    st.subheader(
        "🧪 Test Evaluation"
    )

    eval_col1, eval_col2 = st.columns(2)


    with eval_col1:

        confusion_path = os.path.join(
            RESULTS_DIR,
            "confusion_matrix.png"
        )


        if os.path.exists(
            confusion_path
        ):

            st.image(
                confusion_path,
                caption="Confusion Matrix",
                use_container_width=True
            )

        else:

            st.warning(
                "Confusion matrix not found."
            )


    with eval_col2:

        report_path = os.path.join(
            RESULTS_DIR,
            "classification_report.png"
        )


        if os.path.exists(
            report_path
        ):

            st.image(
                report_path,
                caption="Classification Report",
                use_container_width=True
            )

        else:

            st.warning(
                "Classification report not found."
            )


    st.divider()


    # ======================================================
    # CONFUSION MATRIX SUMMARY
    # ======================================================

    st.subheader(
        "📋 Confusion Matrix Summary"
    )

    matrix_col1, matrix_col2 = st.columns(2)


    with matrix_col1:

        st.write(
            "**Actual Fire**"
        )

        st.write(
            "Correctly detected: **98**"
        )

        st.write(
            "Missed Fire: **16**"
        )


    with matrix_col2:

        st.write(
            "**Actual No Fire**"
        )

        st.write(
            "Correctly detected: **36**"
        )

        st.write(
            "False Fire Alarm: **1**"
        )


# ==========================================================
# ABOUT TAB
# ==========================================================

with about_tab:

    st.header(
        "ℹ️ About PyroGuard"
    )


    st.markdown(
        """
        ## 🔥 PyroGuard

        **PyroGuard** is an AI-powered real-time forest fire
        detection and emergency response system developed using
        a custom Convolutional Neural Network (CNN).

        The system analyzes camera frames and classifies them
        into two categories:

        - 🔥 **Fire**
        - 🌲 **No Fire**

        When fire is detected, PyroGuard initiates an emergency
        response workflow consisting of fire verification,
        alarm activation, evidence capture and AI-generated
        evacuation guidance.

        ---

        ## 🎯 Objectives

        - Detect fire from visual camera input.
        - Reduce false fire detection.
        - Provide real-time monitoring.
        - Trigger an alarm after confirmed fire detection.
        - Capture visual evidence.
        - Generate emergency evacuation guidance.

        ---

        ## 🧠 AI Model

        PyroGuard Version 1 uses a **Custom CNN architecture**
        trained for binary Fire / No-Fire classification.

        **Input:** 224 × 224 × 3 RGB image

        The architecture contains convolutional layers,
        batch normalization, max pooling, global average
        pooling, dense layers and dropout.

        ---

        ## 📊 Model Performance

        **Training Accuracy:** 92.20%

        **Independent Test Accuracy:** 88.74%

        **Fire Precision:** 98.99%

        **Fire Recall:** 85.96%

        **No-Fire Recall:** 97.30%

        ---

        ## 🚨 Emergency Response

        PyroGuard integrates:

        🔔 Fire Alarm

        ⏱️ Fire Detection Timer

        📸 Evidence Capture

        🤖 AI Evacuation Guidelines

        This creates an end-to-end workflow from visual fire
        detection to emergency response.

        ---

        ## 🔮 Future Scope

        Future versions can explore lightweight deep-learning
        architectures such as MobileNet for edge deployment,
        improved inference speed and deployment on resource-
        constrained devices.
        """
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "PyroGuard • Version 1 • Custom CNN "

    "• AI-Powered Fire Detection & Emergency Response"
)