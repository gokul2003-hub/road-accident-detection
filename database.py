from sqlalchemy import create_engine, Column, Integer, String, Float, JSON, DateTime, Boolean, text
from sqlalchemy.orm import declarative_base, sessionmaker
import datetime
import sqlite3

Base = declarative_base()

class VideoTask(Base):
    __tablename__ = 'video_tasks'
    id = Column(Integer, primary_key=True)
    filename = Column(String)
    status = Column(String, default='PENDING')  # PENDING, PROCESSING, COMPLETED, FAILED
    fps = Column(Float, default=30.0)
    total_vehicles = Column(Integer, default=0)
    high_risk_count = Column(Integer, default=0)
    accidents_detected = Column(Integer, default=0)
    predictive_hits = Column(Integer, default=0)
    predictive_misses = Column(Integer, default=0)
    predictive_accuracy = Column(Float, default=0.0)
    processed_frames = Column(Integer, default=0)
    output_video = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class Event(Base):
    __tablename__ = 'events'
    id = Column(Integer, primary_key=True)
    task_id = Column(Integer)
    time = Column(String)
    type = Column(String)
    message = Column(String)
    snapshot = Column(String, nullable=True)

class ProcessedFrame(Base):
    __tablename__ = 'processed_frames'
    id = Column(Integer, primary_key=True)
    task_id = Column(Integer)
    frame_index = Column(Integer)
    image_path = Column(String)  # Path to the saved processed frame image

engine = create_engine('sqlite:///road_accident.db', connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _ensure_column(column_name, ddl):
    with sqlite3.connect("road_accident.db") as conn:
        rows = conn.execute("PRAGMA table_info(video_tasks)").fetchall()
        existing = {row[1] for row in rows}
        if column_name not in existing:
            conn.execute(f"ALTER TABLE video_tasks ADD COLUMN {ddl}")
            conn.commit()


def init_db():
    Base.metadata.create_all(bind=engine)
    _ensure_column("predictive_hits", "predictive_hits INTEGER DEFAULT 0")
    _ensure_column("predictive_misses", "predictive_misses INTEGER DEFAULT 0")
    _ensure_column("predictive_accuracy", "predictive_accuracy FLOAT DEFAULT 0")
    _ensure_column("processed_frames", "processed_frames INTEGER DEFAULT 0")
    _ensure_column("output_video", "output_video VARCHAR")
    # Enable WAL mode for better concurrent performance
    with engine.connect() as conn:
        conn.execute(text("PRAGMA journal_mode=WAL"))
