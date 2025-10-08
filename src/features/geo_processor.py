"""Geospatial feature processing and normalization."""

import logging
import numpy as np
from typing import List, Tuple
from geopy.distance import geodesic

logger = logging.getLogger(__name__)


class GeoProcessor:
    """Process and normalize geospatial features."""
    
    def __init__(self):
        """Initialize geo processor."""
        # Latitude range: -90 to 90
        # Longitude range: -180 to 180
        self.lat_min, self.lat_max = -90.0, 90.0
        self.lon_min, self.lon_max = -180.0, 180.0
    
    def normalize_coordinates(
        self, 
        latitude: float, 
        longitude: float
    ) -> Tuple[float, float]:
        """Normalize lat/lon to [0, 1] range.
        
        Args:
            latitude: Latitude in degrees
            longitude: Longitude in degrees
            
        Returns:
            Tuple of (normalized_lat, normalized_lon)
        """
        norm_lat = (latitude - self.lat_min) / (self.lat_max - self.lat_min)
        norm_lon = (longitude - self.lon_min) / (self.lon_max - self.lon_min)
        return norm_lat, norm_lon
    
    def create_geo_features(
        self, 
        latitude: float, 
        longitude: float
    ) -> np.ndarray:
        """Create geospatial feature vector.
        
        Args:
            latitude: Latitude in degrees
            longitude: Longitude in degrees
            
        Returns:
            Numpy array with geo features [norm_lat, norm_lon, sin_lat, cos_lon]
        """
        # Normalize coordinates
        norm_lat, norm_lon = self.normalize_coordinates(latitude, longitude)
        
        # Add circular encoding for better distance representation
        # Convert to radians for trigonometric functions
        lat_rad = np.radians(latitude)
        lon_rad = np.radians(longitude)
        
        # Sine/cosine encoding preserves circular nature of coordinates
        sin_lat = np.sin(lat_rad)
        cos_lon = np.cos(lon_rad)
        
        return np.array([norm_lat, norm_lon, sin_lat, cos_lon])
    
    def calculate_distance(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float
    ) -> float:
        """Calculate geodesic distance between two points in kilometers.
        
        Args:
            lat1, lon1: First coordinate
            lat2, lon2: Second coordinate
            
        Returns:
            Distance in kilometers
        """
        try:
            distance = geodesic((lat1, lon1), (lat2, lon2)).kilometers
            return distance
        except Exception as e:
            logger.warning(f"Error calculating distance: {e}")
            return 10000.0  # Return large distance on error
    
    def geo_similarity(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        scale: float = 500.0
    ) -> float:
        """Calculate geographic similarity score (0-1).
        
        Uses inverse distance with exponential decay.
        
        Args:
            lat1, lon1: First coordinate
            lat2, lon2: Second coordinate
            scale: Distance scale in km (default 500km)
            
        Returns:
            Similarity score from 0 (far) to 1 (same location)
        """
        distance = self.calculate_distance(lat1, lon1, lat2, lon2)
        
        # Inverse distance with normalization
        # Score approaches 1 at distance 0, approaches 0 at large distances
        similarity = 1.0 / (1.0 + distance / scale)
        
        return similarity
    
    def batch_create_geo_features(
        self, 
        coordinates: List[Tuple[float, float]]
    ) -> np.ndarray:
        """Create geo features for multiple coordinate pairs.
        
        Args:
            coordinates: List of (latitude, longitude) tuples
            
        Returns:
            Numpy array of shape (n_coords, 4)
        """
        features = np.array([
            self.create_geo_features(lat, lon)
            for lat, lon in coordinates
        ])
        
        logger.info(f"Created geo features: {features.shape}")
        return features
