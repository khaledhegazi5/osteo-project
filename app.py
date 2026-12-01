"""
موقع تشخيص مبدئي لهشاشة العظام
1) رفع صورة أشعة -> الموديل يدي تشخيص مبدئي + نصايح بسيطة
2) استبيان بيانات المريض -> نسبة خطر (لو موديل البيانات متدرب)
3) شات بوت بيتعلم من faq.csv
4) أقرب دكتور باستخدام K-Nearest Neighbors

التشغيل:
    streamlit run app.py
"""
import json
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.neighbors import NearestNeighbors

MODELS_DIR = "models"
SAMPLES_DIR = "samples"                 # صور مثال للهشاشة (من dataset/test)
FRACTURE_SAMPLES_DIR = "samples_fracture"  # صور مثال للكسور (من fracture_dataset/test)
DISCLAIMER = ("ده تشخيص مبدئي بالذكاء الاصطناعي ومش مؤكد 100%. "
              "التشخيص الأكيد بيكون بفحص كثافة العظام (DEXA) عند الدكتور.")
FRACTURE_DISCLAIMER = ("ده تشخيص مبدئي بالذكاء الاصطناعي ومش مؤكد 100%. "
                       "لو فيه ألم أو ورم أو مش قادر تحرك المكان، روح طوارئ أو دكتور عظام فورًا.")

ADVICE = {
    "normal": [("🥛", "حافظ على أكل فيه كالسيوم (لبن، جبنة، زبادي)."),
               ("☀️", "اتعرض للشمس شوية كل يوم عشان فيتامين D."),
               ("🚶", "امشي أو اعمل رياضة بانتظام.")],
    "osteopenia": [("🩺", "دي مرحلة قبل الهشاشة — يُفضل تكشف عند دكتور عظام."),
                   ("🥛", "زوّد الكالسيوم وفيتامين D في الأكل (والمكملات باستشارة الدكتور)."),
                   ("🚶", "رياضة تحمّل وزن زي المشي وطلوع السلم."),
                   ("🚭", "قلل التدخين والمشروبات الغازية والكافيين.")],
    "osteoporosis": [("🩺", "لازم تروح لدكتور عظام في أقرب وقت لعمل فحص DEXA."),
                     ("💡", "خلي بالك من الوقوع: إضاءة كويسة وشيل السجاجيد اللي بتزحلق."),
                     ("💊", "متاخدش أي علاج أو مكملات من غير وصفة الدكتور."),
                     ("📍", "شوف أقرب دكتور عظام من تبويب 'أقرب دكتور'.")],
}
FRACTURE_ADVICE = {
    "fractured": [("🚑", "روح لدكتور عظام أو طوارئ في أقرب وقت."),
                  ("🛑", "متحركش المكان المصاب، وثبّته بحاجة جامدة لو تقدر."),
                  ("🧊", "حط تلج ملفوف في فوطة 15–20 دقيقة عشان الورم."),
                  ("📍", "شوف أقرب دكتور عظام من تبويب 'أقرب دكتور'.")],
    "not fractured": [("✅", "الموديل مش شايف كسر واضح في الصورة."),
                      ("🩺", "لو الألم مستمر أو فيه ورم، اكشف برضه — فيه كسور صغيرة صعب تبان."),
                      ("🧊", "لو فيه كدمة: راحة + تلج + رفع المكان.")],
}
LABELS = {  # الاسم بالعربي + اللون + الأيقونة (المفاتيح بحروف صغيرة)
    "normal": ("طبيعي", "#1E9E6A", "✅"),
    "osteopenia": ("قلة كثافة العظام", "#E08A00", "⚠️"),
    "osteoporosis": ("هشاشة العظام", "#D64545", "🚨"),
    "fractured": ("فيه كسر", "#D64545", "🚨"),
    "not fractured": ("مفيش كسر", "#1E9E6A", "✅"),
}


def key(cls):
    """توحيد اسم الفئة: Not_Fractured / not fractured -> not fractured"""
    return str(cls).lower().replace("_", " ").replace("-", " ").strip()

# ترجمة أسئلة الاستبيان (داتا سيت Kaggle: Lifestyle Factors Influencing Osteoporosis)
COL_AR = {"Age": "السن", "Gender": "النوع", "Hormonal Changes": "التغيرات الهرمونية",
          "Family History": "حد في العيلة عنده هشاشة؟", "Race/Ethnicity": "العِرق",
          "Body Weight": "الوزن", "Calcium Intake": "الكالسيوم في الأكل",
          "Vitamin D Intake": "فيتامين D", "Physical Activity": "النشاط البدني",
          "Smoking": "التدخين", "Alcohol Consumption": "الكحوليات",
          "Medical Conditions": "أمراض تانية", "Medications": "أدوية بتاخدها",
          "Prior Fractures": "حصلك كسر قبل كده؟"}
VAL_AR = {"Male": "ذكر", "Female": "أنثى", "Yes": "أيوه", "No": "لأ", "None": "لا يوجد",
          "Normal": "طبيعي", "Postmenopausal": "بعد انقطاع الطمث", "Underweight": "أقل من الطبيعي",
          "Low": "قليل", "Adequate": "كفاية", "Sufficient": "كفاية", "Insufficient": "مش كفاية",
          "Active": "نشيط", "Sedentary": "قليل الحركة", "Moderate": "متوسط",
          "Corticosteroids": "كورتيزون", "Rheumatoid Arthritis": "روماتويد",
          "Hyperthyroidism": "نشاط زيادة في الغدة الدرقية", "Caucasian": "أبيض",
          "Asian": "آسيوي", "African American": "أفريقي"}

# ================= التصميم (CSS) =================
st.set_page_config(page_title="Bone Fracture & Osteoporosis Detection", page_icon="🦴",
                   layout="centered", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;800&display=swap');

html, body, [class*="css"], .stApp, p, h1, h2, h3, h4, label, button, input, textarea,
.stMarkdown, .stTabs [data-baseweb="tab"] { font-family: 'Cairo', sans-serif !important; }

.stApp { direction: rtl; }
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3 { text-align: right; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }
#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; }

/* الهيدر */
.hero {
  background: linear-gradient(135deg, #0E7C86 0%, #13A4A4 60%, #6FD3C9 100%);
  color: white; border-radius: 22px; padding: 34px 30px; margin-bottom: 18px;
  box-shadow: 0 10px 30px rgba(14,124,134,.25);
}
.hero h1 { color: white !important; font-size: 1.9rem; line-height: 1.3; font-weight: 800; margin: 0; }
.hero p  { color: #E9FBF9 !important; font-size: 1.05rem; margin: 6px 0 0 0; }
.badges span {
  display: inline-block; background: rgba(255,255,255,.18); padding: 4px 12px;
  border-radius: 999px; margin: 12px 0 0 6px; font-size: .85rem;
}

/* التبويبات */
.stTabs [data-baseweb="tab-list"] { gap: 6px; flex-direction: row-reverse; justify-content: flex-end; }
.stTabs [data-baseweb="tab"] {
  background: #E6F2F3; border-radius: 12px 12px 0 0; padding: 8px 16px; font-weight: 600;
}
.stTabs [aria-selected="true"] { background: #0E7C86 !important; color: white !important; }

/* الكروت */
.card {
  background: white; border-radius: 18px; padding: 20px 22px; margin: 10px 0;
  box-shadow: 0 4px 18px rgba(31,45,61,.07); border: 1px solid #E3EEF0;
}
.result-card { border-right: 8px solid var(--c); }
.result-title { font-size: 1.5rem; font-weight: 800; color: var(--c); margin: 0; }
.result-sub { color: #5B6B7B; margin: 2px 0 0 0; }
.tip { display: flex; gap: 10px; align-items: flex-start; padding: 8px 0;
       border-bottom: 1px dashed #E3EEF0; }
.tip:last-child { border-bottom: none; }
.tip .ic { font-size: 1.3rem; }

.bar-row { margin: 8px 0; }
.bar-label { display: flex; justify-content: space-between; font-size: .95rem; }
.bar-bg { background: #EEF4F5; border-radius: 999px; height: 12px; overflow: hidden; }
.bar-fill { height: 12px; border-radius: 999px; }

.note { background: #FFF6E5; border: 1px solid #F5D9A3; color: #7A5200;
        border-radius: 14px; padding: 12px 16px; font-size: .92rem; margin-top: 12px; }

.doc-card { display: flex; justify-content: space-between; align-items: center; }
.doc-name { font-weight: 700; font-size: 1.05rem; }
.doc-dist { background: #E6F2F3; color: #0E7C86; border-radius: 999px;
            padding: 4px 12px; font-weight: 700; white-space: nowrap; }

.stButton > button { border-radius: 12px; font-weight: 700; padding: 6px 20px; }
.footer { text-align: center !important; color: #8A99A8; font-size: .85rem; margin-top: 40px; }
</style>
""", unsafe_allow_html=True)


# ---------------- تحميل الموديلات ----------------
@st.cache_resource
def load_image_model(model_file, classes_file):
    path = os.path.join(MODELS_DIR, model_file)
    if not os.path.exists(path):
        return None, None
    import tensorflow as tf
    model = tf.keras.models.load_model(path)
    with open(os.path.join(MODELS_DIR, classes_file)) as f:
        classes = json.load(f)
    return model, classes


@st.cache_resource
def load_tabular_model():
    path = os.path.join(MODELS_DIR, "tabular_model.joblib")
    if not os.path.exists(path):
        return None
    import joblib
    return joblib.load(path)


def predict_xray(model, classes, img: Image.Image):
    img = img.convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img, dtype="float32"), 0)
    probs = model.predict(arr, verbose=0)[0]
    return {c: float(p) for c, p in zip(classes, probs)}


def show_result(probs, advice, disclaimer):
    best = max(probs, key=probs.get)
    name, color, icon = LABELS.get(key(best), (best, "#0E7C86", "🔎"))
    st.markdown(f"""
    <div class="card result-card" style="--c:{color}">
      <p class="result-title">{icon} {name}</p>
      <p class="result-sub">النتيجة المبدئية — نسبة الثقة {probs[best]*100:.1f}%</p>
    </div>""", unsafe_allow_html=True)

    bars = ""
    for cls, p in sorted(probs.items(), key=lambda x: -x[1]):
        n, c, _ = LABELS.get(key(cls), (cls, "#0E7C86", ""))
        bars += f"""<div class="bar-row"><div class="bar-label"><span>{n}</span>
                    <b>{p*100:.1f}%</b></div><div class="bar-bg">
                    <div class="bar-fill" style="width:{p*100:.1f}%;background:{c}"></div>
                    </div></div>"""
    st.markdown(f'<div class="card"><b>احتمال كل حالة</b>{bars}</div>', unsafe_allow_html=True)

    tips = "".join(f'<div class="tip"><span class="ic">{i}</span><span>{t}</span></div>'
                   for i, t in advice.get(key(best), []))
    st.markdown(f'<div class="card"><b>💡 نصايح بسيطة</b>{tips}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="note">⚠️ {disclaimer}</div>', unsafe_allow_html=True)


def image_tab(tab_id, model_file, classes_file, samples_dir, title, hint, train_cmd,
              advice, disclaimer):
    """تبويب رفع صورة أشعة + تشخيص (بيستخدم لتبويب الهشاشة وتبويب الكسور)"""
    model, classes = load_image_model(model_file, classes_file)
    if model is None:
        st.warning(f"لسه مفيش موديل. شغّل الأول: {train_cmd}")
        return
    st.markdown(f'<div class="card"><b>{title}</b><br>'
                f'<span style="color:#5B6B7B">{hint}</span></div>', unsafe_allow_html=True)
    file = st.file_uploader(title, type=["png", "jpg", "jpeg"],
                            label_visibility="collapsed", key=f"up_{tab_id}")

    samples = []
    if os.path.isdir(samples_dir):
        samples = sorted(f for f in os.listdir(samples_dir)
                         if f.lower().endswith((".png", ".jpg", ".jpeg")))
    state = f"sample_{tab_id}"
    if samples:
        c1, c2 = st.columns([3, 1])
        pick = c1.selectbox("أو جرّب صورة مثال:", samples,
                            label_visibility="collapsed", key=f"sel_{tab_id}")
        if c2.button("جرّب المثال", width="stretch", key=f"btn_{tab_id}"):
            st.session_state[state] = pick

    img = None
    if file:
        img = Image.open(file)
        st.session_state.pop(state, None)
    elif st.session_state.get(state):
        img = Image.open(os.path.join(samples_dir, st.session_state[state]))

    if img is not None:
        col_img, col_res = st.columns([2, 3])
        with col_img:
            st.image(img, width="stretch")
        with col_res:
            with st.spinner("الموديل بيحلل الصورة..."):
                probs = predict_xray(model, classes, img)
            show_result(probs, advice, disclaimer)


# ---------------- K-Nearest: أقرب دكتور ----------------
def nearest_doctors(lat, lon, k=3, csv="doctors.csv"):
    docs = pd.read_csv(csv)
    coords = np.radians(docs[["lat", "lon"]].values)
    knn = NearestNeighbors(n_neighbors=min(k, len(docs)), metric="haversine")
    knn.fit(coords)
    dist, idx = knn.kneighbors(np.radians([[lat, lon]]))
    result = docs.iloc[idx[0]].copy()
    result["km"] = (dist[0] * 6371).round(1)  # نصف قطر الأرض
    return result


# ---------------- شات بوت (بيتعلم من faq.csv) ----------------
from chatbot import FAQBot


@st.cache_resource
def load_bot():
    return FAQBot("faq.csv")


def chatbot_reply(msg: str) -> str:
    return load_bot().reply(msg)[0]


# ================= واجهة الموقع =================
st.markdown("""
<div class="hero">
  <h1 style="direction:ltr;text-align:right !important">🦴 Bone Fracture &amp; Osteoporosis Detection</h1>
  <p>كشف مبدئي للكسور وهشاشة العظام من صورة الأشعة بالذكاء الاصطناعي</p>
  <div class="badges"><span>🦴 كشف الكسور</span><span>🧠 Deep Learning</span><span>💬 شات بوت</span>
  <span>📍 أقرب دكتور (KNN)</span></div>
</div>""", unsafe_allow_html=True)

tab0, tab1, tab2, tab3, tab4 = st.tabs(
    ["🩻 كشف الكسور", "📷 هشاشة العظام", "📋 استبيان", "💬 شات بوت", "📍 أقرب دكتور"])

with tab0:
    image_tab("fracture", "fracture_model.keras", "fracture_classes.json", FRACTURE_SAMPLES_DIR,
              "ارفع صورة أشعة للعضمة المصابة", "أي مكان في الجسم: إيد، رجل، كوع، كتف، حوض... (PNG أو JPG)",
              "python train_xray.py --data fracture_dataset --name fracture --clean",
              FRACTURE_ADVICE, FRACTURE_DISCLAIMER)

with tab1:
    image_tab("osteo", "xray_model.keras", "classes.json", SAMPLES_DIR,
              "ارفع صورة أشعة الركبة", "لكشف هشاشة العظام — PNG أو JPG ويُفضل تكون صورة واضحة",
              "python train_xray.py --data dataset", ADVICE, DISCLAIMER)

with tab2:
    bundle = load_tabular_model()
    if bundle is None:
        st.info("الاستبيان هيشتغل بعد ما تدرّب موديل البيانات: python train_tabular.py --csv osteoporosis.csv")
    else:
        st.markdown('<div class="card"><b>جاوب على الأسئلة دي وهنحسبلك نسبة الخطر</b></div>',
                    unsafe_allow_html=True)
        ref = pd.read_csv("osteoporosis.csv") if os.path.exists("osteoporosis.csv") else None
        inputs = {}
        cols = st.columns(2)
        for i, col in enumerate(bundle["columns"]):
            with cols[i % 2]:
                if col in bundle["cat_cols"]:
                    opts = sorted(ref[col].fillna("None").astype(str).unique()) if ref is not None else ["None"]
                    inputs[col] = st.selectbox(COL_AR.get(col, col), opts,
                                               format_func=lambda v: VAL_AR.get(v, v))
                else:
                    inputs[col] = st.number_input(COL_AR.get(col, col), min_value=0, max_value=110, value=50)
        if st.button("احسب الخطر", type="primary"):
            model_t = bundle["model"]
            proba = model_t.predict_proba(pd.DataFrame([inputs]))[0]
            pos = list(model_t.classes_).index(1) if 1 in model_t.classes_ else -1
            risk = proba[pos] * 100
            color = "#1E9E6A" if risk < 40 else "#E08A00" if risk < 70 else "#D64545"
            st.markdown(f"""<div class="card result-card" style="--c:{color}">
                <p class="result-title">احتمال الإصابة: {risk:.1f}%</p></div>
                <div class="note">⚠️ {DISCLAIMER}</div>""", unsafe_allow_html=True)

with tab3:
    if "chat" not in st.session_state:
        st.session_state.chat = [("assistant", "أهلًا! 👋 اسألني أي سؤال عن هشاشة العظام.")]
    st.caption("أمثلة: إيه أعراض الهشاشة؟ — آكل إيه عشان عضمي؟ — هل الهشاشة وراثية؟")
    for role, text in st.session_state.chat:
        st.chat_message(role, avatar="🦴" if role == "assistant" else "🙂").write(text)
    q = st.chat_input("اكتب سؤالك...")
    if q:
        st.session_state.chat += [("user", q), ("assistant", chatbot_reply(q))]
        st.rerun()

with tab4:
    st.markdown('<div class="card"><b>حط مكانك</b><br><span style="color:#5B6B7B">'
                'تقدر تجيب خط العرض والطول من Google Maps (اضغط على مكانك وهيظهروا)</span></div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    lat = c1.number_input("Latitude", value=30.0444, format="%.4f")
    lon = c2.number_input("Longitude", value=31.2357, format="%.4f")
    k = st.slider("عدد الدكاترة", 1, 5, 3)
    if st.button("🔍 دوّر على أقرب دكتور", type="primary"):
        res = nearest_doctors(lat, lon, k)
        for _, r in res.iterrows():
            st.markdown(f"""<div class="card doc-card">
                <div><div class="doc-name">👨‍⚕️ {r['name']}</div>
                <div style="color:#5B6B7B">{r['area']} — 📞 {r['phone']}</div></div>
                <div class="doc-dist">{r['km']} كم</div></div>""", unsafe_allow_html=True)
        st.map(res.rename(columns={"lat": "latitude", "lon": "longitude"}))

with st.expander("ℹ️ عن المشروع وإزاي تستخدمه"):
    st.write("الموقع فيه موديلين ذكاء اصطناعي (MobileNetV2 - Transfer Learning): "
             "واحد متدرب على آلاف صور الأشعة عشان يكتشف الكسور في أي مكان في الجسم، "
             "والتاني متدرب على أشعة الركبة عشان يفرّق بين العظم الطبيعي وقلة الكثافة والهشاشة.")
    st.write("1. اختار التبويب (كسور أو هشاشة) وارفع صورة الأشعة  \n2. شوف النتيجة والنصايح  \n"
             "3. اسأل الشات بوت  \n4. دوّر على أقرب دكتور")

st.markdown('<p class="footer">Bone Fracture &amp; Osteoporosis Detection 🦴</p>',
            unsafe_allow_html=True)
