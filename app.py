
from pathlib import Path
from datetime import datetime
import io
import re
import hashlib

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
from ultralytics import YOLO


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / (
    "runs/detect/runs/detect/"
    "moneysense_training/weights/best.pt"
)

DATA_DIR = BASE_DIR / "data"
HISTORY_FILE = DATA_DIR / "transactions.csv"

DATA_DIR.mkdir(parents=True, exist_ok=True)

CURRENCY_VALUES = {
    "0.25 pound": 0.25,
    "0.25 pound m": 0.25,
    "0.50 pound": 0.50,
    "0.50 pound m": 0.50,
    "1 pound": 1,
    "1 pound m": 1,
    "5 pounds": 5,
    "10 pound": 10,
    "10 pound new": 10,
    "20 pounds": 20,
    "50 pounds": 50,
    "100 pounds": 100,
    "200 pounds": 200,
}

st.set_page_config(
    page_title="MoneySense AI",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. PROFESSIONAL DESIGN SYSTEM
# =====================================================

st.markdown("""
<style>

:root {
    --ms-ink: #172B3A;
    --ms-muted: #647789;
    --ms-green: #079B82;
    --ms-green-dark: #067765;
    --ms-bg: #F3F7F8;
    --ms-border: #DCE7EB;
    --ms-white: #FFFFFF;
}

.stApp {
    background:
        radial-gradient(circle at 8% 0%,
        rgba(7,155,130,.08), transparent 28%),
        linear-gradient(180deg,
        #F7FAFB 0%, #EFF5F6 100%);
    color: var(--ms-ink);
}

[data-testid="stHeader"] {
    background: rgba(247,250,251,.82);
}

.block-container {
    max-width: 1380px;
    padding-top: 1.6rem;
    padding-bottom: 3.2rem;
}

h1, h2, h3, h4, p, label,
[data-testid="stMarkdownContainer"] {
    color: var(--ms-ink);
}

h1, h2, h3 {
    letter-spacing: -.35px;
}

.main-title {
    text-align: center;
    font-size: clamp(2.1rem, 4vw, 3rem);
    line-height: 1.12;
    font-weight: 900;
    color: #087F70;
    letter-spacing: -1.4px;
    margin: .3rem 0 .35rem;
}

.subtitle {
    text-align: center;
    color: var(--ms-muted);
    font-size: 1rem;
    margin: 0 auto 1.2rem;
}

.section-box {
    background: var(--ms-white);
    border: 1px solid var(--ms-border);
    border-radius: 18px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 24px rgba(23,43,58,.045);
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid var(--ms-border);
    border-radius: 16px;
    padding: 1rem 1.1rem;
    box-shadow: 0 5px 18px rgba(23,43,58,.035);
}

[data-testid="stMetricValue"] {
    color: var(--ms-green-dark);
    font-weight: 800;
}

[data-testid="stMetricLabel"] {
    color: var(--ms-muted);
    font-weight: 650;
}

div.stButton > button,
div.stDownloadButton > button {
    background: linear-gradient(
        135deg, #079B82 0%, #087765 100%
    );
    color: #FFFFFF !important;
    border: 0;
    border-radius: 12px;
    min-height: 45px;
    font-weight: 750;
    padding: .55rem 1rem;
    box-shadow: 0 5px 13px rgba(7,155,130,.16);
    transition: transform .15s ease;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background: linear-gradient(
        135deg, #078873 0%, #056858 100%
    );
    color: #FFFFFF !important;
    transform: translateY(-1px);
}

div.stButton > button p,
div.stDownloadButton > button p {
    color: #FFFFFF !important;
    font-weight: 750;
}

div[data-testid="stFileUploader"],
div[data-testid="stCameraInput"],
div[data-testid="stAudioInput"] {
    background: #FFFFFF;
    border: 1px solid var(--ms-border);
    border-radius: 14px;
    padding: 12px;
}

div[data-testid="stAlert"] {
    border-radius: 13px;
    border: 1px solid rgba(7,155,130,.12);
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg, #EAF2F3 0%, #E4EFF0 100%
    );
    border-right: 1px solid #D6E3E6;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #304B5B;
}

[data-testid="stRadio"] label {
    font-weight: 600;
}

[data-baseweb="select"] > div,
[data-baseweb="input"] > div {
    border-radius: 10px;
    border-color: var(--ms-border);
}

hr {
    border-color: var(--ms-border);
}

footer, #MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SESSION STATE
# =====================================================

DEFAULTS = {

    "camera_open": False,
    "change_camera_open": False,

    "main_detections": [],
    "change_detections": [],

    "main_image": None,
    "main_annotated": None,

    "change_image": None,
    "change_annotated": None,

    "main_token": None,
    "change_token": None,

    "main_batch_token": None,
    "main_batch_results": [],

    "change_batch_token": None,
    "change_batch_results": [],

    "voice_price": None,
    "transactions": None,
    "last_spoken": None,

    "pending_voice_price": None,
    "recognized_voice_text": None,

    "purchase_cash": 0.0,
    "purchase_price": 0.0,

    "pending_purchase_cash": None,

    "returned_cash": None,

    "purchase_cash_input": 0.0,
    "purchase_price_input": 0.0,
}

for key, value in DEFAULTS.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 4. AI MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


try:

    model = load_model()

except Exception as error:

    st.error(f"AI Model Error: {error}")
    st.stop()


# =====================================================
# 5. TRANSACTION STORAGE
# =====================================================

TRANSACTION_COLUMNS = [
    "Transaction ID",
    "Date",
    "Time",
    "Currency Total",
    "Purchase Price",
    "Change Due",
    "Returned Change",
    "Verification Status"
]


def load_transactions():

    if HISTORY_FILE.exists():

        try:

            df = pd.read_csv(HISTORY_FILE)

            for column in TRANSACTION_COLUMNS:

                if column not in df.columns:
                    df[column] = None

            return df[TRANSACTION_COLUMNS]

        except Exception:

            return pd.DataFrame(
                columns=TRANSACTION_COLUMNS
            )

    return pd.DataFrame(
        columns=TRANSACTION_COLUMNS
    )


if st.session_state.transactions is None:

    st.session_state.transactions = load_transactions()


def save_transaction(
    currency_total,
    purchase_price,
    change_due,
    returned_change=None,
    verification_status="Not verified"
):

    now = datetime.now()

    transaction = {

        "Transaction ID": now.strftime(
            "%Y%m%d%H%M%S%f"
        ),

        "Date": now.strftime("%Y-%m-%d"),

        "Time": now.strftime("%H:%M:%S"),

        "Currency Total": currency_total,

        "Purchase Price": purchase_price,

        "Change Due": change_due,

        "Returned Change": returned_change,

        "Verification Status": verification_status,
    }

    df = st.session_state.transactions

    df = pd.concat(
        [df, pd.DataFrame([transaction])],
        ignore_index=True
    )

    df.to_csv(
        HISTORY_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    st.session_state.transactions = df


# =====================================================
# 6. IMAGE DETECTION
# =====================================================

def image_token(image_bytes):

    return hashlib.md5(image_bytes).hexdigest()


def analyze_image(image_bytes):

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    image_array = np.array(image)

    results = model.predict(
        source=image_array,
        conf=0.25,
        iou=0.50,
        verbose=False
    )

    result = results[0]

    annotated = result.plot()[:, :, ::-1]

    detections = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls.item())

            confidence = float(box.conf.item())

            class_name = model.names[class_id]

            detections.append({

                "name": class_name,

                "confidence": confidence

            })

    return image_array, annotated, detections


def calculate_total(detections):

    return round(
        sum(
            CURRENCY_VALUES.get(item["name"], 0)
            for item in detections
        ),
        2
    )


def analyze_multiple_images(image_data):

    results = []

    for index, item in enumerate(image_data):

        original, annotated, detections = analyze_image(
            item["bytes"]
        )

        results.append({

            "filename": item["name"],

            "original": original,

            "annotated": annotated,

            "detections": detections

        })

    return results


def render_detection_editor(
    detections,
    key_prefix
):

    verified = []

    for index, item in enumerate(detections):

        options = [
            "Ignore detection"
        ] + list(CURRENCY_VALUES.keys())

        current = item["name"]

        if current not in options:

            current = "Ignore detection"

        selected = st.selectbox(

            f"Currency {index + 1}",

            options,

            index=options.index(current),

            key=f"{key_prefix}_{index}"

        )

        item["name"] = (
            None
            if selected == "Ignore detection"
            else selected
        )

        st.caption(
            f"AI Confidence: {item['confidence']:.2%}"
        )

        if item["name"] is not None:

            verified.append(item)

    return verified


# =====================================================
# 7. ARABIC VOICE ASSISTANT
# =====================================================

def speak_arabic(message):

    try:

        from gtts import gTTS

        audio_buffer = io.BytesIO()

        tts = gTTS(
            text=message,
            lang="ar",
            slow=False
        )

        tts.write_to_fp(audio_buffer)

        audio_buffer.seek(0)

        st.audio(
            audio_buffer,
            format="audio/mpeg"
        )

    except Exception:

        st.warning(
            "تعذر إنشاء الصوت. تأكد من اتصال الإنترنت "
            "وتثبيت مكتبة gTTS."
        )


def normalize_arabic_digits(text):

    digit_map = str.maketrans(
        "٠١٢٣٤٥٦٧٨٩",
        "0123456789"
    )

    return text.translate(digit_map)


ARABIC_NUMBERS = {

    "صفر": 0,
    "واحد": 1,
    "واحدة": 1,

    "اثنين": 2,
    "اتنين": 2,
    "اثنان": 2,

    "ثلاثة": 3,
    "ثلاثه": 3,

    "أربعة": 4,
    "اربعة": 4,

    "خمسة": 5,
    "خمسه": 5,

    "ستة": 6,
    "سته": 6,

    "سبعة": 7,
    "سبعه": 7,

    "ثمانية": 8,
    "تمانية": 8,

    "تسعة": 9,
    "تسعه": 9,

    "عشرة": 10,
    "عشره": 10,

    "عشرين": 20,
    "ثلاثين": 30,
    "أربعين": 40,
    "اربعين": 40,
    "خمسين": 50,
    "ستين": 60,
    "سبعين": 70,
    "ثمانين": 80,
    "تسعين": 90,

    "مائة": 100,
    "مية": 100,
    "مئه": 100,

    "مئتان": 200,
    "ميتين": 200,
    "مائتين": 200,
}


def parse_spoken_price(text):

    text = normalize_arabic_digits(text)

    match = re.search(
        r"\d+(?:[.,]\d+)?",
        text
    )

    if match:

        return float(
            match.group().replace(",", ".")
        )

    words = text.split()

    values = [

        ARABIC_NUMBERS[word]

        for word in words

        if word in ARABIC_NUMBERS

    ]

    if not values:

        return None

    if (
        len(values) >= 2
        and values[0] >= 20
        and values[0] % 10 == 0
    ):

        return float(values[0] + values[1])

    return float(sum(values))


def recognize_arabic_audio(audio_file):

    try:

        import speech_recognition as sr

        recognizer = sr.Recognizer()

        audio = sr.AudioFile(
            io.BytesIO(audio_file.getvalue())
        )

        with audio as source:

            recorded_audio = recognizer.record(source)

        return recognizer.recognize_google(
            recorded_audio,
            language="ar-EG"
        )

    except Exception:

        st.error(
            "لم نتمكن من فهم الصوت. "
            "حاول التسجيل مرة أخرى أو اكتب السعر."
        )

        return None


# =====================================================
# 8. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">MoneySense AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Egyptian Currency Assistant'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.success(
    "AI currency recognition is ready · YOLO11n connected"
)


# =====================================================
# 9. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("💰 MoneySense AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Currency Scanner",
        "Purchase Assistant",
        "Transaction History",
        "Financial Dashboard"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Accessible Egyptian Currency Recognition"
)


# =====================================================
# 10. CURRENCY SCANNER - MULTI IMAGE
# =====================================================

if page == "Currency Scanner":

    st.header("📷 Currency Scanner")

    st.write(
        "Upload multiple Egyptian banknote images "
        "or capture images using your camera. "
        "The AI will analyze all images and calculate "
        "their combined value."
    )

    camera_col, upload_col = st.columns(2)

    camera_image = None

    uploaded_images = []

    # -------------------------------------------------
    # CAMERA
    # -------------------------------------------------

    with camera_col:

        st.subheader("📷 Camera Scanner")

        if not st.session_state.camera_open:

            if st.button(
                "📷 Open Camera",
                key="open_main_camera"
            ):

                st.session_state.camera_open = True
                st.rerun()

        else:

            if st.button(
                "✖ Close Camera",
                key="close_main_camera"
            ):

                st.session_state.camera_open = False
                st.rerun()

            camera_image = st.camera_input(
                "Capture banknotes",
                key="main_camera"
            )

    # -------------------------------------------------
    # MULTIPLE IMAGE UPLOAD
    # -------------------------------------------------

    with upload_col:

        st.subheader("🖼️ Multiple Image Upload")

        uploaded_images = st.file_uploader(

            "Choose multiple currency images",

            type=["jpg", "jpeg", "png"],

            accept_multiple_files=True,

            key="main_multi_upload"

        )

        if uploaded_images:

            st.success(
                f"{len(uploaded_images)} image(s) selected."
            )

    # -------------------------------------------------
    # COLLECT IMAGES
    # -------------------------------------------------

    image_data = []

    if uploaded_images:

        for index, file in enumerate(uploaded_images):

            image_data.append({

                "name": file.name,

                "bytes": file.getvalue()

            })

    if camera_image is not None:

        image_data.append({

            "name": "Camera Capture",

            "bytes": camera_image.getvalue()

        })

    # -------------------------------------------------
    # PROCESS IMAGES
    # -------------------------------------------------

    if image_data:

        batch_token = hashlib.md5(
            b"".join(
                item["name"].encode("utf-8")
                + item["bytes"]
                for item in image_data
            )
        ).hexdigest()

        if (
            batch_token
            != st.session_state.main_batch_token
        ):

            st.session_state.main_batch_token = batch_token

            st.session_state.main_batch_results = []

        st.info(
            f"📁 Total selected images: {len(image_data)}"
        )

        # -------------------------------------------------
        # ANALYZE ALL IMAGES
        # -------------------------------------------------

        if not st.session_state.main_batch_results:

            if st.button(
                "🔍 Analyze All Images",
                key="analyze_all_images"
            ):

                try:

                    progress = st.progress(0)

                    results_batch = []

                    with st.spinner(
                        "Analyzing all currency images..."
                    ):

                        for index, item in enumerate(image_data):

                            original, annotated, detections = (
                                analyze_image(item["bytes"])
                            )

                            results_batch.append({

                                "filename": item["name"],

                                "original": original,

                                "annotated": annotated,

                                "detections": detections

                            })

                            progress.progress(
                                (index + 1) / len(image_data)
                            )

                    st.session_state.main_batch_results = (
                        results_batch
                    )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Image analysis failed: {error}"
                    )

        # -------------------------------------------------
        # DISPLAY RESULTS
        # -------------------------------------------------

        if st.session_state.main_batch_results:

            st.divider()

            st.header(
                "📊 Multi-Image Detection Results"
            )

            all_detections = []

            for image_index, result in enumerate(
                st.session_state.main_batch_results
            ):

                st.subheader(
                    f"Image {image_index + 1}: "
                    f"{result['filename']}"
                )

                image_col, result_col = st.columns(
                    [1.3, 1]
                )

                with image_col:

                    st.image(
                        result["annotated"],
                        use_container_width=True
                    )

                with result_col:

                    st.markdown(
                        "**Detected Banknotes**"
                    )

                    detections = result["detections"]

                    if detections:

                        verified = render_detection_editor(

                            detections,

                            (
                                f"batch_{batch_token}_"
                                f"{image_index}"
                            )

                        )

                        all_detections.extend(verified)

                    else:

                        st.warning(
                            "No currency detected in this image."
                        )

                st.divider()

            # -------------------------------------------------
            # COMBINED SUMMARY
            # -------------------------------------------------

            total = calculate_total(all_detections)

            detected_count = len(all_detections)

            unique_types = len(
                set(
                    item["name"]
                    for item in all_detections
                )
            )

            st.header(
                "💰 Combined Financial Summary"
            )

            metric1, metric2, metric3 = st.columns(3)

            with metric1:

                st.metric(
                    "Total Amount",
                    f"{total:.2f} EGP"
                )

            with metric2:

                st.metric(
                    "Detected Banknotes",
                    detected_count
                )

            with metric3:

                st.metric(
                    "Unique Currency Types",
                    unique_types
                )

            # -------------------------------------------------
            # CURRENCY BREAKDOWN
            # -------------------------------------------------

            st.subheader(
                "📊 Currency Breakdown"
            )

            currency_counts = {}

            for item in all_detections:

                name = item["name"]

                currency_counts[name] = (
                    currency_counts.get(name, 0) + 1
                )

            if currency_counts:

                breakdown = []

                for name, quantity in currency_counts.items():

                    unit_value = CURRENCY_VALUES[name]

                    breakdown.append({

                        "Currency": name,

                        "Quantity": quantity,

                        "Unit Value (EGP)": unit_value,

                        "Subtotal (EGP)": (
                            quantity * unit_value
                        )

                    })

                breakdown_df = pd.DataFrame(breakdown)

                st.dataframe(
                    breakdown_df,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.warning(
                    "No valid currency detections found."
                )

            st.divider()

            # -------------------------------------------------
            # VOICE TOTAL
            # -------------------------------------------------

            if st.button(
                "🔊 Speak Combined Total",
                key="speak_batch_total"
            ):

                speak_arabic(
                    f"إجمالي قيمة جميع العملات "
                    f"هو {total} جنيه مصري"
                )

            # -------------------------------------------------
            # TRANSFER TO PURCHASE ASSISTANT
            # -------------------------------------------------

            if st.button(
                "🛒 Use Total in Purchase Assistant",
                key="transfer_batch_total"
            ):

                st.session_state.pending_purchase_cash = (
                    float(total)
                )

                st.success(
                    "Combined amount ready. "
                    "Open Purchase Assistant from the sidebar."
                )

            # -------------------------------------------------
            # RESET SCAN
            # -------------------------------------------------

            if st.button(
                "🔄 Start New Scan",
                key="reset_batch_scan"
            ):

                st.session_state.main_batch_results = []

                st.session_state.main_batch_token = None

                st.rerun()

    else:

        st.info(
            "Upload one or more images, or open the camera "
            "to start currency recognition."
        )


# =====================================================
# 11. PURCHASE ASSISTANT
# =====================================================

if page == "Purchase Assistant":

    st.header("🛒 Purchase Assistant")

    st.write(
        "Calculate the correct change, use Arabic voice input "
        "for the purchase price, and verify the returned "
        "banknotes."
    )

    # -------------------------------------------------
    # APPLY PENDING TRANSFER BEFORE WIDGET CREATION
    # -------------------------------------------------

    if st.session_state.pending_purchase_cash is not None:

        transferred_amount = float(
            st.session_state.pending_purchase_cash
        )

        st.session_state.purchase_cash = transferred_amount

        st.session_state.purchase_cash_input = (
            transferred_amount
        )

        st.session_state.pending_purchase_cash = None

    # -------------------------------------------------
    # APPLY VOICE PRICE BEFORE WIDGET CREATION
    # -------------------------------------------------

    if st.session_state.pending_voice_price is not None:

        voice_amount = float(
            st.session_state.pending_voice_price
        )

        st.session_state.purchase_price = voice_amount

        st.session_state.purchase_price_input = voice_amount

        st.session_state.pending_voice_price = None

    # -------------------------------------------------
    # STEP 1
    # -------------------------------------------------

    st.subheader("Step 1 — Money Given")

    cash_total = st.number_input(

        "Total money given (EGP)",

        min_value=0.0,

        step=1.0,

        key="purchase_cash_input"

    )

    st.session_state.purchase_cash = float(cash_total)

    # -------------------------------------------------
    # STEP 2
    # -------------------------------------------------

    st.subheader("Step 2 — Purchase Price")

    price = st.number_input(

        "Enter purchase price (EGP)",

        min_value=0.0,

        step=1.0,

        key="purchase_price_input"

    )

    st.session_state.purchase_price = float(price)

    # -------------------------------------------------
    # VOICE INPUT
    # -------------------------------------------------

    st.subheader("🎙️ Voice Price Input")

    st.caption(
        "Record the purchase price in Arabic. "
        "The recognized amount will fill the price field."
    )

    voice_recording = None

    if hasattr(st, "audio_input"):

        voice_recording = st.audio_input(
            "Record purchase price",
            key="price_voice"
        )

    if voice_recording is not None:

        voice_token = image_token(
            voice_recording.getvalue()
        )

        if voice_token != st.session_state.voice_price:

            recognized_text = recognize_arabic_audio(
                voice_recording
            )

            if recognized_text:

                parsed_price = parse_spoken_price(
                    recognized_text
                )

                st.session_state.recognized_voice_text = (
                    recognized_text
                )

                if parsed_price is not None:

                    st.session_state.pending_voice_price = (
                        float(parsed_price)
                    )

                    st.session_state.voice_price = voice_token

                    st.rerun()

                else:

                    st.warning(
                        "Could not extract a numeric price."
                    )

            st.session_state.voice_price = voice_token

    if st.session_state.recognized_voice_text:

        st.info(
            f"Voice recognized: "
            f"{st.session_state.recognized_voice_text}"
        )

        st.success(
            f"Purchase price: "
            f"{price:.2f} EGP"
        )

    st.divider()

    # -------------------------------------------------
    # CALCULATE CHANGE
    # -------------------------------------------------

    if st.button(
        "🧮 Calculate Change",
        key="calculate_change"
    ):

        if cash_total <= 0:

            st.error(
                "Please enter the amount of money given."
            )

        elif price > cash_total:

            st.error(
                "Insufficient money. "
                "The purchase price exceeds the amount given."
            )

        else:

            change_due = round(
                cash_total - price,
                2
            )

            st.session_state.purchase_cash = float(
                cash_total
            )

            st.session_state.purchase_price = float(
                price
            )

            st.success(
                f"Change Due: {change_due:.2f} EGP"
            )

            speak_arabic(
                f"المبلغ المدفوع {cash_total} جنيه. "
                f"سعر الشراء {price} جنيه. "
                f"الباقي المطلوب {change_due} جنيه مصري."
            )

    # -------------------------------------------------
    # EXPECTED CHANGE
    # -------------------------------------------------

    if cash_total > 0 and cash_total >= price:

        expected_change = round(
            cash_total - price,
            2
        )

        st.metric(
            "Expected Change",
            f"{expected_change:.2f} EGP"
        )

        st.divider()

        # -------------------------------------------------
        # STEP 3 - VERIFY RETURNED CHANGE
        # -------------------------------------------------

        st.subheader(
            "Step 3 — Verify Returned Change"
        )

        st.write(
            "Upload multiple images of the returned banknotes "
            "or capture them using the camera."
        )

        change_camera_col, change_upload_col = (
            st.columns(2)
        )

        returned_image = None

        uploaded_change_images = []

        with change_camera_col:

            if not st.session_state.change_camera_open:

                if st.button(
                    "📷 Open Change Camera",
                    key="open_change_camera"
                ):

                    st.session_state.change_camera_open = True
                    st.rerun()

            else:

                if st.button(
                    "✖ Close Change Camera",
                    key="close_change_camera"
                ):

                    st.session_state.change_camera_open = False
                    st.rerun()

                returned_image = st.camera_input(
                    "Capture returned money",
                    key="change_camera"
                )

        with change_upload_col:

            uploaded_change_images = st.file_uploader(

                "Upload returned money images",

                type=["jpg", "jpeg", "png"],

                accept_multiple_files=True,

                key="change_multi_upload"

            )

        # -------------------------------------------------
        # COLLECT RETURNED IMAGES
        # -------------------------------------------------

        change_image_data = []

        if uploaded_change_images:

            for file in uploaded_change_images:

                change_image_data.append({

                    "name": file.name,

                    "bytes": file.getvalue()

                })

        if returned_image is not None:

            change_image_data.append({

                "name": "Camera Capture",

                "bytes": returned_image.getvalue()

            })

        # -------------------------------------------------
        # ANALYZE RETURNED IMAGES
        # -------------------------------------------------

        if change_image_data:

            change_batch_token = hashlib.md5(
                b"".join(
                    item["name"].encode("utf-8")
                    + item["bytes"]
                    for item in change_image_data
                )
            ).hexdigest()

            if (
                change_batch_token
                != st.session_state.change_batch_token
            ):

                st.session_state.change_batch_token = (
                    change_batch_token
                )

                st.session_state.change_batch_results = []

            st.info(
                f"Returned cash images: "
                f"{len(change_image_data)}"
            )

            if not st.session_state.change_batch_results:

                if st.button(
                    "🔍 Analyze Returned Change",
                    key="analyze_returned_batch"
                ):

                    try:

                        progress = st.progress(0)

                        results_batch = []

                        with st.spinner(
                            "Checking returned banknotes..."
                        ):

                            for index, item in enumerate(
                                change_image_data
                            ):

                                original, annotated, detections = (
                                    analyze_image(item["bytes"])
                                )

                                results_batch.append({

                                    "filename": item["name"],

                                    "original": original,

                                    "annotated": annotated,

                                    "detections": detections

                                })

                                progress.progress(
                                    (index + 1)
                                    / len(change_image_data)
                                )

                        st.session_state.change_batch_results = (
                            results_batch
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(
                            f"Returned-cash analysis failed: {error}"
                        )

            # -------------------------------------------------
            # DISPLAY RETURNED CASH RESULTS
            # -------------------------------------------------

            if st.session_state.change_batch_results:

                all_returned_detections = []

                st.subheader(
                    "Returned Banknote Detection Results"
                )

                for image_index, result in enumerate(
                    st.session_state.change_batch_results
                ):

                    st.markdown(
                        f"**Image {image_index + 1}: "
                        f"{result['filename']}**"
                    )

                    image_col, details_col = st.columns(
                        [1.3, 1]
                    )

                    with image_col:

                        st.image(
                            result["annotated"],
                            use_container_width=True
                        )

                    with details_col:

                        detections = result["detections"]

                        if detections:

                            verified = render_detection_editor(

                                detections,

                                (
                                    f"returned_{change_batch_token}_"
                                    f"{image_index}"
                                )

                            )

                            all_returned_detections.extend(
                                verified
                            )

                        else:

                            st.warning(
                                "No currency detected in this image."
                            )

                    st.divider()

                # -------------------------------------------------
                # VERIFICATION CALCULATION
                # -------------------------------------------------

                actual_change = calculate_total(
                    all_returned_detections
                )

                difference = round(
                    actual_change - expected_change,
                    2
                )

                st.header(
                    "💰 Returned Change Verification"
                )

                metric1, metric2, metric3 = st.columns(3)

                with metric1:

                    st.metric(
                        "Expected Change",
                        f"{expected_change:.2f} EGP"
                    )

                with metric2:

                    st.metric(
                        "Detected Returned Amount",
                        f"{actual_change:.2f} EGP"
                    )

                with metric3:

                    st.metric(
                        "Difference",
                        f"{difference:+.2f} EGP"
                    )

                # -------------------------------------------------
                # STATUS
                # -------------------------------------------------

                if abs(difference) < 0.01:

                    st.success(
                        "Returned amount matches the expected change."
                    )

                    status = "Correct"

                elif difference < 0:

                    st.error(
                        f"Shortage: {abs(difference):.2f} EGP"
                    )

                    status = "Shortage"

                else:

                    st.warning(
                        f"Overpayment: {difference:.2f} EGP"
                    )

                    status = "Excess"

                st.session_state.returned_cash = actual_change

                # -------------------------------------------------
                # VOICE VERIFICATION
                # -------------------------------------------------

                if st.button(
                    "🔊 Speak Change Verification",
                    key="speak_change_verification"
                ):

                    if status == "Correct":

                        message = (
                            "الباقي صحيح. "
                            "المبلغ مطابق للمبلغ المطلوب."
                        )

                    elif status == "Shortage":

                        message = (
                            f"هناك نقص في الباقي "
                            f"بمقدار {abs(difference)} جنيه."
                        )

                    else:

                        message = (
                            f"هناك زيادة في الباقي "
                            f"بمقدار {difference} جنيه."
                        )

                    speak_arabic(message)

                # -------------------------------------------------
                # SAVE TRANSACTION
                # -------------------------------------------------

                if st.button(
                    "💾 Save Completed Transaction",
                    key="save_completed_transaction"
                ):

                    save_transaction(

                        cash_total,

                        price,

                        expected_change,

                        actual_change,

                        status

                    )

                    st.success(
                        "Transaction saved successfully."
                    )

                    st.session_state.returned_cash = None

                # -------------------------------------------------
                # RESET CHANGE SCAN
                # -------------------------------------------------

                if st.button(
                    "🔄 Reset Returned Change Scan",
                    key="reset_change_scan"
                ):

                    st.session_state.change_batch_results = []

                    st.session_state.change_batch_token = None

                    st.rerun()


# =====================================================
# 12. TRANSACTION HISTORY
# =====================================================

if page == "Transaction History":

    st.header("📋 Transaction History")

    df = load_transactions()

    st.session_state.transactions = df

    if not df.empty:

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(

            "⬇️ Download Transaction History",

            data=df.to_csv(
                index=False,
                encoding="utf-8-sig"
            ),

            file_name="MoneySense_Transactions.csv",

            mime="text/csv"

        )

        st.metric(
            "Total Transactions",
            len(df)
        )

        st.metric(
            "Total Purchase Value",
            f"{pd.to_numeric(df['Purchase Price'], errors='coerce').fillna(0).sum():,.2f} EGP"
        )

    else:

        st.info(
            "No transactions have been saved yet."
        )


# =====================================================
# 13. FINANCIAL DASHBOARD
# =====================================================

if page == "Financial Dashboard":

    st.header("📊 Financial Dashboard")

    df = load_transactions()

    if not df.empty:

        for column in [
            "Currency Total",
            "Purchase Price",
            "Change Due",
            "Returned Change"
        ]:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            ).fillna(0)

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Transactions",
                len(df)
            )

        with col2:

            st.metric(
                "Total Purchase Value",
                f"{df['Purchase Price'].sum():,.2f} EGP"
            )

        with col3:

            st.metric(
                "Total Money Given",
                f"{df['Currency Total'].sum():,.2f} EGP"
            )

        st.divider()

        st.subheader("Purchase Activity")

        chart_df = df[
            ["Date", "Purchase Price"]
        ].copy()

        chart_df = chart_df.groupby(
            "Date"
        )["Purchase Price"].sum()

        st.bar_chart(chart_df)

        st.subheader("Verification Results")

        status_counts = df[
            "Verification Status"
        ].value_counts()

        st.bar_chart(status_counts)

        st.subheader("Recent Transactions")

        st.dataframe(
            df.tail(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "Complete and save transactions to "
            "display financial statistics."
        )


# =====================================================
# 14. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div class="subtitle">
        MoneySense AI
        <br>
        Powered by YOLO11n
        <br>
        Intelligent Egyptian Currency Recognition
    </div>
    """,
    unsafe_allow_html=True
)
