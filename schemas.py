from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class OrderBase(BaseModel):
    customer_name: str = Field(..., min_length=1, max_length=255)
    product_description: str = Field(..., min_length=1)
    status: Literal["Pending", "Processing", "Completed"] = "Pending"


class OrderCreate(OrderBase):
    """Schema đầu vào khi tạo đơn hàng mới (priority được AI tự động phân loại)."""

    pass


class OrderUpdate(BaseModel):
    """Schema đầu vào khi cập nhật đơn hàng."""

    customer_name: Optional[str] = Field(None, min_length=1, max_length=255)
    product_description: Optional[str] = Field(None, min_length=1)
    priority: Optional[Literal["High", "Medium", "Low"]] = None
    status: Optional[Literal["Pending", "Processing", "Completed"]] = None


class OrderResponse(BaseModel):
    """Schema đầu ra trả về thông tin đơn hàng."""

    order_id: int
    customer_name: str
    product_description: str
    priority: str
    status: str

    model_config = ConfigDict(from_attributes=True)


class OrderLogResponse(BaseModel):
    """Schema đầu ra cho nhật ký email AI."""

    id: int
    order_id: int
    email_content: str

    model_config = ConfigDict(from_attributes=True)
