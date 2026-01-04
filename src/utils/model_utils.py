"""
Utility functions for model management
"""
import pickle
import json
import joblib
from pathlib import Path
from typing import Any, Dict
from datetime import datetime


class ModelRegistry:
    """Manage model versions and metadata"""
    
    def __init__(self, registry_path: str = "models/model_registry"):
        self.registry_path = Path(registry_path)
        self.registry_path.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.registry_path / "registry_metadata.json"
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        """Load registry metadata"""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {"models": []}
    
    def _save_metadata(self):
        """Save registry metadata"""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def save_model(self, model: Any, model_name: str, metrics: Dict, 
                   params: Dict = None) -> str:
        """
        Save model with versioning
        
        Args:
            model: Trained model object
            model_name: Base name for the model
            metrics: Model performance metrics
            params: Model parameters
            
        Returns:
            Version identifier
        """
        # Generate version
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        version = f"{model_name}_v{timestamp}"
        
        # Save model
        model_path = self.registry_path / f"{version}.joblib"
        joblib.dump(model, model_path)
        
        # Save metadata
        model_info = {
            "version": version,
            "model_name": model_name,
            "timestamp": timestamp,
            "model_path": str(model_path),
            "metrics": metrics,
            "params": params,
            "is_active": False
        }
        
        self.metadata["models"].append(model_info)
        self._save_metadata()
        
        return version
    
    def load_model(self, version: str = None) -> Any:
        """
        Load model by version
        
        Args:
            version: Model version (if None, loads active model)
            
        Returns:
            Loaded model object
        """
        if version is None:
            # Load active model
            active_models = [m for m in self.metadata["models"] if m.get("is_active")]
            if not active_models:
                raise ValueError("No active model found")
            version = active_models[0]["version"]
        
        # Find model info
        model_info = next((m for m in self.metadata["models"] 
                          if m["version"] == version), None)
        
        if model_info is None:
            raise ValueError(f"Model version {version} not found")
        
        # Load model
        model_path = Path(model_info["model_path"])
        return joblib.load(model_path)
    
    def set_active_model(self, version: str):
        """
        Set a model version as active
        
        Args:
            version: Model version to activate
        """
        # Deactivate all models
        for model in self.metadata["models"]:
            model["is_active"] = False
        
        # Activate specified version
        for model in self.metadata["models"]:
            if model["version"] == version:
                model["is_active"] = True
                break
        
        self._save_metadata()
    
    def get_active_model_info(self) -> Dict:
        """
        Get information about the active model
        
        Returns:
            Active model metadata
        """
        active_models = [m for m in self.metadata["models"] if m.get("is_active")]
        if not active_models:
            raise ValueError("No active model found")
        return active_models[0]
    
    def list_models(self) -> list:
        """
        List all registered models
        
        Returns:
            List of model metadata
        """
        return self.metadata["models"]
    
    def cleanup_old_versions(self, keep_n: int = 5):
        """
        Remove old model versions, keeping only the n most recent
        
        Args:
            keep_n: Number of versions to keep
        """
        if len(self.metadata["models"]) <= keep_n:
            return
        
        # Sort by timestamp
        sorted_models = sorted(self.metadata["models"], 
                             key=lambda x: x["timestamp"], 
                             reverse=True)
        
        # Keep recent versions and active model
        models_to_keep = sorted_models[:keep_n]
        active_models = [m for m in self.metadata["models"] if m.get("is_active")]
        
        # Add active model if not in keep list
        for active in active_models:
            if active not in models_to_keep:
                models_to_keep.append(active)
        
        # Remove old models
        for model in self.metadata["models"]:
            if model not in models_to_keep:
                model_path = Path(model["model_path"])
                if model_path.exists():
                    model_path.unlink()
        
        # Update metadata
        self.metadata["models"] = models_to_keep
        self._save_metadata()
