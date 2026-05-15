from sqlalchemy import Column, Integer, String, Float, DateTime
from datetime import datetime
from database.db_config import Base

class TrainingLog(Base):
    __tablename__ = "training_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    run_id = Column(String, index=True)
    epoch = Column(Integer)
    iteration = Column(Integer)
    loss = Column(Float)
    accuracy = Column(Float)
    learning_rate = Column(Float)
    status = Column(String) # running | finished | failed
    created_at = Column(DateTime, default=datetime.utcnow)
