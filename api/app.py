"""
FastAPI Application for Medical Anomaly Detection
Provides REST API endpoints for inference and monitoring
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.inference.predict import Predictor
from src.monitoring.model_metrics import ModelMonitor
from src.monitoring.data_drift import DriftDetector
from src.utils.logger import Logger
import uvicorn

# Initialize logger
logger = Logger.get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Medical Anomaly Detection API",
    description="API for detecting anomalies in medical reports",
    version="1.0.0"
)

# Initialize components
try:
    predictor = Predictor()
    monitor = ModelMonitor()
    drift_detector = DriftDetector()
    logger.info("API components initialized successfully")
except Exception as e:
    logger.warning(f"Could not initialize some components: {str(e)}")
    predictor = None
    monitor = None
    drift_detector = None


# Pydantic models for request/response
class MedicalReport(BaseModel):
    """Medical report data model"""
    patient_id: str = Field(..., description="Unique patient identifier")
    age: int = Field(..., ge=0, le=120, description="Patient age")
    gender: str = Field(..., description="Patient gender (Male/Female/Other)")
    hemoglobin: Optional[float] = Field(None, description="Hemoglobin level (g/dL)")
    glucose: Optional[float] = Field(None, description="Glucose level (mg/dL)")
    cholesterol_total: Optional[float] = Field(None, description="Total cholesterol (mg/dL)")
    cholesterol_ldl: Optional[float] = Field(None, description="LDL cholesterol (mg/dL)")
    cholesterol_hdl: Optional[float] = Field(None, description="HDL cholesterol (mg/dL)")
    triglycerides: Optional[float] = Field(None, description="Triglycerides (mg/dL)")
    wbc_count: Optional[float] = Field(None, description="White blood cell count")
    rbc_count: Optional[float] = Field(None, description="Red blood cell count")
    platelet_count: Optional[float] = Field(None, description="Platelet count")
    systolic_bp: Optional[float] = Field(None, description="Systolic blood pressure")
    diastolic_bp: Optional[float] = Field(None, description="Diastolic blood pressure")
    creatinine: Optional[float] = Field(None, description="Creatinine level")
    alt: Optional[float] = Field(None, description="ALT level")
    ast: Optional[float] = Field(None, description="AST level")
    
    class Config:
        json_schema_extra = {
            "example": {
                "patient_id": "P12345",
                "age": 45,
                "gender": "Male",
                "hemoglobin": 14.5,
                "glucose": 95,
                "cholesterol_total": 180,
                "cholesterol_ldl": 110,
                "cholesterol_hdl": 55,
                "triglycerides": 120,
                "wbc_count": 7500,
                "rbc_count": 5.0,
                "platelet_count": 250000,
                "systolic_bp": 120,
                "diastolic_bp": 80,
                "creatinine": 1.0,
                "alt": 25,
                "ast": 22
            }
        }


class PredictionResponse(BaseModel):
    """Prediction response model"""
    prediction: int = Field(..., description="0 = Normal, 1 = Abnormal")
    prediction_label: str = Field(..., description="Human-readable prediction")
    confidence: float = Field(..., description="Prediction confidence (0-1)")
    model_version: str = Field(..., description="Model version used")
    timestamp: str = Field(..., description="Prediction timestamp")


class BatchPredictionRequest(BaseModel):
    """Batch prediction request model"""
    reports: List[MedicalReport] = Field(..., description="List of medical reports")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    model_version: Optional[str]


# API Endpoints

@app.get("/", response_model=Dict)
async def root():
    """Root endpoint with API information"""
    return {
        "name": "Medical Anomaly Detection API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "predict_batch": "/predict/batch",
            "monitoring": "/monitoring/status",
            "model_info": "/model/info"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    model_loaded = predictor is not None
    model_version = None
    
    if model_loaded:
        try:
            model_version = predictor.model_version
        except:
            pass
    
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_version": model_version
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict_single(report: MedicalReport, background_tasks: BackgroundTasks):
    """
    Make prediction on a single medical report
    
    Args:
        report: Medical report data
        
    Returns:
        Prediction result with confidence
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert to dict
        report_dict = report.dict()
        
        # Make prediction
        result = predictor.predict_single(report_dict)
        
        # Log prediction in background
        if monitor:
            background_tasks.add_task(monitor.log_prediction, result)
        
        logger.info(f"Prediction made for patient {report.patient_id}: {result['prediction_label']}")
        
        return result
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=List[PredictionResponse])
async def predict_batch(request: BatchPredictionRequest, background_tasks: BackgroundTasks):
    """
    Make predictions on multiple medical reports
    
    Args:
        request: Batch of medical reports
        
    Returns:
        List of prediction results
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert to list of dicts
        reports = [r.dict() for r in request.reports]
        
        # Make predictions
        results = predictor.predict_batch(reports)
        
        # Log predictions in background
        if monitor:
            background_tasks.add_task(monitor.log_predictions_batch, results)
        
        logger.info(f"Batch prediction made for {len(results)} reports")
        
        return results
    
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/monitoring/status")
async def get_monitoring_status(hours: int = 24):
    """
    Get monitoring status and statistics
    
    Args:
        hours: Number of hours to look back (default: 24)
        
    Returns:
        Monitoring report
    """
    if monitor is None:
        raise HTTPException(status_code=503, detail="Monitoring not available")
    
    try:
        report = monitor.get_monitoring_report(hours=hours)
        return report
    
    except Exception as e:
        logger.error(f"Monitoring status error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get monitoring status: {str(e)}")


@app.get("/model/info")
async def get_model_info():
    """Get information about the active model"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        model_info = predictor.model_registry.get_active_model_info()
        
        return {
            "version": model_info['version'],
            "model_name": model_info['model_name'],
            "timestamp": model_info['timestamp'],
            "metrics": model_info.get('metrics', {}),
            "is_active": model_info['is_active']
        }
    
    except Exception as e:
        logger.error(f"Model info error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")


@app.get("/model/feature-importance")
async def get_feature_importance():
    """Get feature importance from the model (if available)"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        importance = predictor.get_feature_importance()
        
        if not importance:
            return {"message": "Feature importance not available for this model type"}
        
        return importance
    
    except Exception as e:
        logger.error(f"Feature importance error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get feature importance: {str(e)}")


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"}
    )


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    logger.info("Medical Anomaly Detection API started")
    logger.info("API documentation available at /docs")


# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Medical Anomaly Detection API shutting down")


if __name__ == "__main__":
    # Run the API
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
