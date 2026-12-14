from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import pickle
from typing import Optional

from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
import httpx
from sqlalchemy.orm import Session, joinedload

from database import Base, SessionLocal, engine, get_db
import models
import schemas

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("order_ai_app")

MODEL_PATH = BASE_DIR / "model" / "priority_model.pkl"
TEMPLATES_DIR = BASE_DIR / "templates"
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
priority_model = None


def load_priority_model():
    """Nạp mô hình ML (.pkl) một lần duy nhất khi ứng dụng khởi động."""
    global priority_model
    if priority_model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file mô hình tại {MODEL_PATH}. "
                "Vui lòng chạy 'python train_model.py' trước."
            )
        with MODEL_PATH.open("rb") as f:
            priority_model = pickle.load(f)
        logger.info("Đã nạp thành công mô hình ML từ %s", MODEL_PATH)
    return priority_model


def predict_priority(product_description: str) -> str:
    """Dự đoán mức độ ưu tiên (High / Medium / Low) từ mô tả sản phẩm."""
    model = load_priority_model()
    prediction = model.predict([product_description.strip()])[0]
    logger.info("AI phân loại '%s' -> %s", product_description[:60], prediction)
    return str(prediction)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Khởi tạo bảng CSDL và nạp mô hình ML khi FastAPI khởi động."""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Đã đồng bộ schema bảng CSDL (orders, order_logs).")
    except Exception:
        logger.exception("Lỗi khi khởi tạo bảng cơ sở dữ liệu.")

    try:
        load_priority_model()
    except Exception:
        logger.exception("Lỗi khi nạp mô hình ML khi khởi động.")

    yield


app = FastAPI(
    title="Hệ thống Phân loại & Quản lý Đơn hàng Thông minh",
    description="FastAPI + SQLAlchemy + Scikit-learn + OpenAI BackgroundTasks",
    version="1.0.0",
    lifespan=lifespan,
)


async def draft_email_task(
    order_id: int, customer_name: str, product_description: str
) -> None:
    """Tác vụ nền gọi OpenAI-compatible API soạn email cho đơn hàng High và lưu vào order_logs."""
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=True)

    api_key = (os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
    if not api_key:
        logger.warning(
            "Bỏ qua soạn email cho đơn #%s vì chưa cấu hình OPENAI_API_KEY / LLM_API_KEY trong .env.",
            order_id,
        )
        return

    model_name = (os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL") or "").strip()
    api_url = os.getenv("LLM_API_URL", "").strip()

    if not api_url:
        is_gemini_key = api_key.startswith(("AQ.", "AIza"))
        if model_name.lower().startswith("gemini") or is_gemini_key:
            api_url = GEMINI_OPENAI_URL
            if not model_name:
                model_name = "gemini-2.5-flash"
        else:
            api_url = OPENAI_API_URL
            if not model_name:
                model_name = "gpt-4o-mini"
    elif not model_name:
        model_name = "gpt-4o-mini"

    prompt = (
        f"Hãy đóng vai bộ phận Chăm sóc Khách hàng cao cấp, viết một email phản hồi chuyên nghiệp "
        f"bằng tiếng Việt để xác nhận đơn hàng ưu tiên cao (High Priority).\n"
        f"- Mã đơn hàng: #{order_id}\n"
        f"- Tên khách hàng: {customer_name}\n"
        f"- Nội dung đơn hàng: {product_description}\n"
        f"Yêu cầu: Có dòng Tiêu đề (Subject), lời chào lịch sự đúng tên khách hàng, "
        f"xác nhận đơn hàng đã được đưa vào luồng xử lý ưu tiên hỏa tốc và lời cảm ơn."
    )

    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "system",
                "content": "Bạn là trợ lý chăm sóc khách hàng chuyên nghiệp, súc tích và lịch sự.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.5,
        "max_tokens": 1500,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(api_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        email_content = data["choices"][0]["message"]["content"].strip()
        logger.info("AI (%s) đã soạn xong email cho đơn hàng #%s.", model_name, order_id)
    except Exception:
        logger.exception("Lỗi khi gọi AI API cho đơn hàng #%s.", order_id)
        return

    # Bắt buộc mở phiên DB mới bên trong BackgroundTasks và đóng trong khối finally
    db = SessionLocal()
    try:
        log_entry = models.OrderLog(order_id=order_id, email_content=email_content)
        db.add(log_entry)
        db.commit()
        logger.info("Đã lưu OrderLog cho đơn hàng #%s vào CSDL.", order_id)
    except Exception:
        db.rollback()
        logger.exception("Lỗi khi lưu OrderLog cho đơn hàng #%s.", order_id)
    finally:
        db.close()


# =====================================================================
# WEB HTML ROUTES (Jinja2 + Bootstrap 5)
# =====================================================================


@app.get("/", include_in_schema=False)
def root():
    """Chuyển hướng trang chủ về danh sách đơn hàng."""
    return RedirectResponse(url="/html/orders", status_code=status.HTTP_302_FOUND)


@app.get("/html/orders", response_class=HTMLResponse)
def html_orders_list(request: Request, db: Session = Depends(get_db)):
    """Hiển thị danh sách đơn hàng và bảng nhật ký Email AI (OrderLogs)."""
    orders = db.query(models.Order).order_by(models.Order.order_id.desc()).all()
    order_logs = (
        db.query(models.OrderLog)
        .options(joinedload(models.OrderLog.order))
        .order_by(models.OrderLog.id.desc())
        .all()
    )
    return templates.TemplateResponse(
        request=request,
        name="orders_list.html",
        context={"orders": orders, "order_logs": order_logs},
    )


@app.get("/html/orders/create", response_class=HTMLResponse)
def html_order_create_form(request: Request):
    """Hiển thị biểu mẫu tạo đơn hàng mới."""
    return templates.TemplateResponse(
        request=request,
        name="order_create.html",
        context={},
    )


@app.post("/html/orders/create")
def html_order_create_submit(
    background_tasks: BackgroundTasks,
    customer_name: str = Form(...),
    product_description: str = Form(...),
    order_status: str = Form("Pending", alias="status"),
    db: Session = Depends(get_db),
):
    """Xử lý tạo đơn hàng mới từ Form Web, AI tự gán priority và kích hoạt email nền."""
    clean_name = customer_name.strip()
    clean_desc = product_description.strip()
    if not clean_name or not clean_desc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tên khách hàng và mô tả đơn hàng không được để trống.",
        )

    valid_statuses = {"Pending", "Processing", "Completed"}
    clean_status = order_status if order_status in valid_statuses else "Pending"

    predicted_priority = predict_priority(clean_desc)

    order = models.Order(
        customer_name=clean_name,
        product_description=clean_desc,
        priority=predicted_priority,
        status=clean_status,
    )
    db.add(order)
    db.commit()
    db.refresh(order)
    logger.info("Web: Đã tạo đơn hàng #%s (priority=%s).", order.order_id, order.priority)

    if order.priority == "High":
        background_tasks.add_task(
            draft_email_task,
            order.order_id,
            order.customer_name,
            order.product_description,
        )

    return RedirectResponse(url="/html/orders", status_code=status.HTTP_303_SEE_OTHER)


@app.get("/html/orders/{order_id}/edit", response_class=HTMLResponse)
def html_order_edit_form(
    order_id: int, request: Request, db: Session = Depends(get_db)
):
    """Hiển thị biểu mẫu chỉnh sửa đơn hàng với dữ liệu cũ điền sẵn."""
    order = db.query(models.Order).filter(models.Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng.")

    return templates.TemplateResponse(
        request=request,
        name="order_edit.html",
        context={"order": order},
    )


@app.post("/html/orders/{order_id}/edit")
def html_order_edit_submit(
    order_id: int,
    customer_name: str = Form(...),
    product_description: str = Form(...),
    priority: str = Form(...),
    order_status: str = Form(..., alias="status"),
    reclassify_ai: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    """Cập nhật đơn hàng từ Form Web và quay về danh sách (PRG pattern)."""
    order = db.query(models.Order).filter(models.Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng.")

    clean_name = customer_name.strip()
    clean_desc = product_description.strip()
    if not clean_name or not clean_desc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tên khách hàng và mô tả đơn hàng không được để trống.",
        )

    order.customer_name = clean_name
    order.product_description = clean_desc

    if reclassify_ai == "on":
        order.priority = predict_priority(clean_desc)
    elif priority in {"High", "Medium", "Low"}:
        order.priority = priority

    if order_status in {"Pending", "Processing", "Completed"}:
        order.status = order_status

    db.commit()
    logger.info("Web: Đã cập nhật đơn hàng #%s.", order.order_id)

    return RedirectResponse(url="/html/orders", status_code=status.HTTP_303_SEE_OTHER)


@app.post("/html/orders/{order_id}/delete")
def html_order_delete(order_id: int, db: Session = Depends(get_db)):
    """Xóa đơn hàng từ Web HTML và quay về danh sách."""
    order = db.query(models.Order).filter(models.Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng.")

    db.delete(order)
    db.commit()
    logger.info("Web: Đã xóa đơn hàng #%s.", order_id)

    return RedirectResponse(url="/html/orders", status_code=status.HTTP_303_SEE_OTHER)


# =====================================================================
# REST API JSON ROUTES (/api/orders)
# =====================================================================


@app.get("/api/orders", response_model=list[schemas.OrderResponse])
def api_get_orders(db: Session = Depends(get_db)):
    """Lấy danh sách tất cả đơn hàng (JSON)."""
    return db.query(models.Order).order_by(models.Order.order_id.desc()).all()


@app.post(
    "/api/orders",
    response_model=schemas.OrderResponse,
    status_code=status.HTTP_201_CREATED,
)
def api_create_order(
    payload: schemas.OrderCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Tạo đơn hàng mới qua API: tự động phân loại priority và chạy nền OpenAI nếu High."""
    predicted_priority = predict_priority(payload.product_description)

    order = models.Order(
        customer_name=payload.customer_name.strip(),
        product_description=payload.product_description.strip(),
        priority=predicted_priority,
        status=payload.status,
    )
    db.add(order)
    db.commit()
    db.refresh(order)
    logger.info("API: Đã tạo đơn hàng #%s (priority=%s).", order.order_id, order.priority)

    if order.priority == "High":
        background_tasks.add_task(
            draft_email_task,
            order.order_id,
            order.customer_name,
            order.product_description,
        )

    return order


@app.put("/api/orders/{order_id}", response_model=schemas.OrderResponse)
def api_update_order(
    order_id: int,
    payload: schemas.OrderUpdate,
    db: Session = Depends(get_db),
):
    """Cập nhật thông tin đơn hàng theo order_id."""
    order = db.query(models.Order).filter(models.Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng.")

    if payload.customer_name is not None:
        order.customer_name = payload.customer_name.strip()
    if payload.product_description is not None:
        order.product_description = payload.product_description.strip()
        if payload.priority is None:
            order.priority = predict_priority(order.product_description)
    if payload.priority is not None:
        order.priority = payload.priority
    if payload.status is not None:
        order.status = payload.status

    db.commit()
    db.refresh(order)
    logger.info("API: Đã cập nhật đơn hàng #%s.", order.order_id)
    return order


@app.delete("/api/orders/{order_id}")
def api_delete_order(order_id: int, db: Session = Depends(get_db)):
    """Xóa đơn hàng theo order_id."""
    order = db.query(models.Order).filter(models.Order.order_id == order_id).first()
    if not order:
        raise HTTPException(status_code=404, detail="Không tìm thấy đơn hàng.")

    db.delete(order)
    db.commit()
    logger.info("API: Đã xóa đơn hàng #%s.", order_id)
    return {"message": "Đã xóa đơn hàng thành công", "order_id": order_id}
