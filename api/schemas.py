from pydantic import BaseModel, field_validator
from typing import List


class SensorReading(BaseModel):
    engine_id: int
    cycle: int
    sensor_data: List[float]

    @field_validator("sensor_data")
    @classmethod
    def validate_sensor_data(cls, v: List[float]) -> List[float]:
        if len(v) != 17:
            raise ValueError(f"sensor_data must contain exactly 17 float values, got {len(v)}")
        return v
