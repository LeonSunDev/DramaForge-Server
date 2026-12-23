from pydantic import BaseModel, Field


class ResourceRequest(BaseModel):
    requires_gpu: bool = False
    required_vram_mb: int | None = Field(default=None, ge=0)
    use_recommended_vram_budget: bool = False
    preferred_gpu_uuid: str | None = Field(default=None, min_length=1, max_length=100)
    exclusive_gpu: bool = True
    resource_type: str = "inference"
