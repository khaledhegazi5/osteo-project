"""
شات بوت بيتعلم من ملف faq.csv (عمودين: question , answer)

الفكرة (Retrieval-based chatbot):
1) نحوّل كل سؤال لأرقام بـ TF-IDF على مستوى الحروف (character n-grams)
   عشان يفهم الكلمة حتى لو مكتوبة بشكل مختلف أو فيها غلطة إملائية.
2) لما المستخدم يسأل، نحسب التشابه (Cosine Similarity) بين سؤاله وكل الأسئلة اللي اتعلمها.
3) نرجّع إجابة أقرب سؤال، ولو التشابه ضعيف نقول إننا مش فاهمين.

عشان تزود معلومات للشات بوت: زوّد سطور في faq.csv وشغّل:
    python chatbot.py
"""
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FALLBACK = ("مش متأكد إني فهمت سؤالك 🙂 جرب تسأل عن: الأعراض، الأسباب، الأكل، "
            "الرياضة، العلاج، التشخيص، أو أقرب دكتور.")


def normalize(text: str) -> str:
    """توحيد الكتابة العربية: أ إ آ -> ا ، ة -> ه ، ى -> ي ، وشيل التشكيل"""
    text = str(text).lower()
    text = re.sub(r"[ً-ْـ]", "", text)  # التشكيل والتطويل
    text = re.sub("[إأآ]", "ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class FAQBot:
    def __init__(self, csv_path="faq.csv", threshold=0.3):
        self.threshold = threshold
        self.df = pd.read_csv(csv_path).dropna()
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.matrix = self.vectorizer.fit_transform(self.df["question"].map(normalize))

    def reply(self, message: str):
        vec = self.vectorizer.transform([normalize(message)])
        scores = cosine_similarity(vec, self.matrix)[0]
        best = scores.argmax()
        if scores[best] < self.threshold:
            return FALLBACK, float(scores[best])
        return self.df.iloc[best]["answer"], float(scores[best])


if __name__ == "__main__":
    bot = FAQBot()
    print(f"الشات بوت اتعلم {len(bot.df)} سؤال. اكتب سؤالك (أو exit للخروج)\n")
    while True:
        q = input("انت: ")
        if q.strip().lower() in {"exit", "خروج"}:
            break
        answer, score = bot.reply(q)
        print(f"البوت: {answer}   (التشابه {score:.2f})\n")
