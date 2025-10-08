"""Pydantic models for company data and relationships."""

from typing import Optional, Literal
from pydantic import BaseModel, Field, EmailStr, validator
from datetime import datetime


class Company(BaseModel):
    """Company data model."""
    
    id: str = Field(..., description="Unique company identifier")
    name: str = Field(..., description="Company name")
    prefix: Optional[str] = Field(None, description="Company name prefix (e.g., The, Global)")
    suffix: str = Field(..., description="Company suffix (e.g., Ltd, Inc, Corp)")
    street_address: str = Field(..., description="Street address")
    city: str = Field(..., description="City")
    state: str = Field(..., description="State/Province")
    country: str = Field(..., description="Country")
    postal_code: str = Field(..., description="Postal/ZIP code")
    latitude: float = Field(..., description="Latitude coordinate")
    longitude: float = Field(..., description="Longitude coordinate")
    email: EmailStr = Field(..., description="Corporate email address")
    email_domain: str = Field(..., description="Email domain")
    phone: str = Field(..., description="Phone number")
    company_type: Literal["parent", "child", "noise"] = Field(..., description="Company type")
    industry: Optional[str] = Field(None, description="Industry sector")
    employee_count: Optional[int] = Field(None, description="Number of employees")
    founded_year: Optional[int] = Field(None, description="Year founded")
    created_at: datetime = Field(default_factory=datetime.now)
    
    @validator('email_domain', pre=True, always=True)
    def extract_email_domain(cls, v, values):
        """Extract domain from email if not provided."""
        if not v and 'email' in values:
            return values['email'].split('@')[1]
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "id": "COMP_001",
                "name": "TechCorp Solutions",
                "prefix": "Global",
                "suffix": "Inc",
                "street_address": "123 Innovation Drive",
                "city": "San Francisco",
                "state": "CA",
                "country": "USA",
                "postal_code": "94105",
                "latitude": 37.7749,
                "longitude": -122.4194,
                "email": "info@techcorp.com",
                "email_domain": "techcorp.com",
                "phone": "+1-415-555-0100",
                "company_type": "parent",
                "industry": "Technology",
                "employee_count": 5000,
                "founded_year": 2010
            }
        }


class Relationship(BaseModel):
    """Parent-child company relationship model."""
    
    child_id: str = Field(..., description="Child company ID")
    parent_id: str = Field(..., description="Parent company ID")
    relationship_type: Literal["subsidiary", "division", "branch", "regional_office"] = Field(
        ..., description="Type of relationship"
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    reason: str = Field(..., description="Reason for relationship")
    created_at: datetime = Field(default_factory=datetime.now)
    
    class Config:
        json_schema_extra = {
            "example": {
                "child_id": "COMP_002",
                "parent_id": "COMP_001",
                "relationship_type": "subsidiary",
                "confidence": 1.0,
                "reason": "Same name pattern, geographic proximity, shared email domain"
            }
        }


class CompanyDataset(BaseModel):
    """Complete dataset model."""
    
    companies: list[Company] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
    
    class Config:
        json_schema_extra = {
            "example": {
                "companies": [],
                "relationships": [],
                "metadata": {
                    "num_parents": 200,
                    "num_children": 800,
                    "num_noise": 200,
                    "generation_date": "2025-10-07",
                    "version": "1.0"
                }
            }
        }
