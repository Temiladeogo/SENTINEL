"""SQLite database layer via SQLAlchemy."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.models import AnomalyEvent, AnomalyStatus, AnomalyType


class Base(DeclarativeBase):
    pass


class AnomalyRecord(Base):
    __tablename__ = "anomalies"

    anomaly_id = Column(String, primary_key=True)
    camera_id = Column(String, nullable=False)
    track_id = Column(Integer, nullable=True)
    type = Column(String, nullable=False)
    timestamp = Column(Float, nullable=False)
    face_id = Column(String, nullable=True)
    clip_path = Column(String, nullable=True)
    status = Column(String, nullable=False, default=AnomalyStatus.DETECTED.value)
    metadata_json = Column(Text, nullable=True)


class KnownFaceRecord(Base):
    __tablename__ = "known_faces"

    face_id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    role = Column(String, nullable=True)
    embedding = Column(Text, nullable=True)


class CameraRecord(Base):
    __tablename__ = "camera_registry"

    camera_id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    location = Column(String, nullable=True)
    stream_url = Column(String, nullable=False)


class Database:
    def __init__(self, db_path: str = "data/surveillance.db") -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}", echo=False)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine)

    def _session(self) -> Session:
        return self.SessionLocal()

    def log_anomaly(self, event: AnomalyEvent) -> None:
        with self._session() as session:
            record = AnomalyRecord(
                anomaly_id=event.anomaly_id,
                camera_id=event.camera_id,
                track_id=event.track_id,
                type=event.anomaly_type.value,
                timestamp=event.timestamp,
                face_id=event.face_id,
                clip_path=event.clip_path,
                status=event.status.value,
                metadata_json=json.dumps(event.metadata),
            )
            session.merge(record)
            session.commit()

    def update_anomaly_status(self, anomaly_id: str, status: AnomalyStatus, clip_path: Optional[str] = None) -> None:
        with self._session() as session:
            record = session.get(AnomalyRecord, anomaly_id)
            if record is None:
                return
            record.status = status.value
            if clip_path:
                record.clip_path = clip_path
            session.commit()

    def list_anomalies(self, limit: int = 100) -> list[dict]:
        with self._session() as session:
            rows = (
                session.query(AnomalyRecord)
                .order_by(AnomalyRecord.timestamp.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "anomaly_id": r.anomaly_id,
                    "camera_id": r.camera_id,
                    "track_id": r.track_id,
                    "type": r.type,
                    "timestamp": r.timestamp,
                    "face_id": r.face_id,
                    "clip_path": r.clip_path,
                    "status": r.status,
                    "metadata": json.loads(r.metadata_json or "{}"),
                }
                for r in rows
            ]

    def register_camera(self, camera_id: str, name: str, stream_url: str, location: str = "") -> None:
        with self._session() as session:
            session.merge(
                CameraRecord(
                    camera_id=camera_id,
                    name=name,
                    location=location,
                    stream_url=str(stream_url),
                )
            )
            session.commit()

    def list_cameras(self) -> list[dict]:
        with self._session() as session:
            rows = session.query(CameraRecord).all()
            return [
                {
                    "camera_id": r.camera_id,
                    "name": r.name,
                    "location": r.location,
                    "stream_url": r.stream_url,
                }
                for r in rows
            ]

    def add_known_face(self, face_id: str, name: str, role: str = "", embedding: Optional[list[float]] = None) -> None:
        with self._session() as session:
            session.merge(
                KnownFaceRecord(
                    face_id=face_id,
                    name=name,
                    role=role,
                    embedding=json.dumps(embedding) if embedding else None,
                )
            )
            session.commit()

    def get_known_faces(self) -> list[dict]:
        with self._session() as session:
            rows = session.query(KnownFaceRecord).all()
            return [
                {
                    "face_id": r.face_id,
                    "name": r.name,
                    "role": r.role,
                    "embedding": json.loads(r.embedding) if r.embedding else None,
                }
                for r in rows
            ]

    def delete_known_face(self, face_id: str) -> None:
        with self._session() as session:
            record = session.get(KnownFaceRecord, face_id)
            if record:
                session.delete(record)
                session.commit()
