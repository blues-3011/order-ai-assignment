from sqlalchemy import Column, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from database import Base


class Order(Base):
    """ORM Model cho bảng orders (đúng 5 cột theo yêu cầu đề bài)."""

    __tablename__ = "orders"

    order_id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    customer_name = Column(String(255), nullable=False)
    product_description = Column(Text, nullable=False)
    priority = Column(String(50), nullable=False, default="Medium")
    status = Column(String(50), nullable=False, default="Pending")

    logs = relationship(
        "OrderLog",
        back_populates="order",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class OrderLog(Base):
    """ORM Model cho bảng order_logs lưu nhật ký email AI (quan hệ 1-N với orders)."""

    __tablename__ = "order_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    order_id = Column(
        Integer,
        ForeignKey("orders.order_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    email_content = Column(Text, nullable=False)

    order = relationship("Order", back_populates="logs")
