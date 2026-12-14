import csv
import pickle
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "orders_dataset.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "priority_model.pkl"


def load_dataset(csv_path: Path) -> tuple[list[str], list[str]]:
    """Đọc cột product_description (X) và priority (y) từ file CSV."""
    descriptions: list[str] = []
    priorities: list[str] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            desc = (row.get("product_description") or "").strip()
            prio = (row.get("priority") or "").strip()
            if desc and prio:
                descriptions.append(desc)
                priorities.append(prio)

    return descriptions, priorities


def train_and_save_model() -> None:
    """Huấn luyện Pipeline TF-IDF + RandomForestClassifier và lưu ra file .pkl."""
    X, y = load_dataset(DATA_PATH)
    print(f"Tổng số mẫu dữ liệu: {len(X)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Độ chính xác (Accuracy): {accuracy * 100:.2f}%")
    print("\nBáo cáo phân loại chi tiết:")
    print(classification_report(y_test, y_pred))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(pipeline, f)
    print(f"Đã lưu mô hình thành công tại: {MODEL_PATH}")

    # Kiểm tra nạp lại model và dự đoán thử 3 câu mô tả mẫu
    with MODEL_PATH.open("rb") as f:
        loaded_model = pickle.load(f)

    samples = [
        "Giao hỏa tốc 10 laptop cho khách VIP khai trương ngày mai",
        "Đơn hàng văn phòng phẩm giao tiêu chuẩn trong tuần",
        "Hàng phụ kiện giá rẻ giao chậm tiết kiệm không gấp",
    ]
    print("\nKiểm tra dự đoán mẫu sau khi nạp lại .pkl:")
    for text, pred in zip(samples, loaded_model.predict(samples)):
        print(f"  - '{text}' => {pred}")


if __name__ == "__main__":
    train_and_save_model()
