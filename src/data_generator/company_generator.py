"""Generate synthetic company data with realistic attributes."""

import random
from typing import List, Tuple
from faker import Faker
from .models import Company
import logging

logger = logging.getLogger(__name__)


class CompanyGenerator:
    """Generate realistic company data."""
    
    # Company name patterns
    PREFIXES = [
        None, "The", "Global", "International", "United", "National",
        "New", "Advanced", "Premier", "Elite", "Royal"
    ]
    
    SUFFIXES = [
        "Inc", "Ltd", "LLC", "Corp", "Corporation", "Company", "Co",
        "Plc", "GmbH", "SA", "AG", "Group", "Holdings", "Enterprises",
        "Industries", "Systems", "Solutions", "Technologies", "Services"
    ]
    
    INDUSTRIES = [
        "Technology", "Finance", "Healthcare", "Manufacturing", "Retail",
        "Construction", "Energy", "Transportation", "Telecommunications",
        "Consulting", "Real Estate", "Media", "Pharmaceuticals", "Automotive"
    ]
    
    # Major cities with coordinates for parent companies
    MAJOR_CITIES = [
        {"city": "New York", "state": "NY", "country": "USA", "lat": 40.7128, "lon": -74.0060},
        {"city": "London", "state": "England", "country": "UK", "lat": 51.5074, "lon": -0.1278},
        {"city": "San Francisco", "state": "CA", "country": "USA", "lat": 37.7749, "lon": -122.4194},
        {"city": "Tokyo", "state": "Tokyo", "country": "Japan", "lat": 35.6762, "lon": 139.6503},
        {"city": "Singapore", "state": "Singapore", "country": "Singapore", "lat": 1.3521, "lon": 103.8198},
        {"city": "Frankfurt", "state": "Hesse", "country": "Germany", "lat": 50.1109, "lon": 8.6821},
        {"city": "Sydney", "state": "NSW", "country": "Australia", "lat": -33.8688, "lon": 151.2093},
        {"city": "Toronto", "state": "ON", "country": "Canada", "lat": 43.6532, "lon": -79.3832},
        {"city": "Dubai", "state": "Dubai", "country": "UAE", "lat": 25.2048, "lon": 55.2708},
        {"city": "Hong Kong", "state": "Hong Kong", "country": "China", "lat": 22.3193, "lon": 114.1694},
        {"city": "Paris", "state": "Île-de-France", "country": "France", "lat": 48.8566, "lon": 2.3522},
        {"city": "Chicago", "state": "IL", "country": "USA", "lat": 41.8781, "lon": -87.6298},
        {"city": "Boston", "state": "MA", "country": "USA", "lat": 42.3601, "lon": -71.0589},
        {"city": "Seattle", "state": "WA", "country": "USA", "lat": 47.6062, "lon": -122.3321},
    ]
    
    def __init__(self, seed: int = 42):
        """Initialize generator with optional seed for reproducibility."""
        self.fake = Faker()
        Faker.seed(seed)
        random.seed(seed)
        self.company_counter = 0
    
    def _generate_base_name(self) -> str:
        """Generate a base company name."""
        patterns = [
            lambda: self.fake.company().split()[0],  # First word of company name
            lambda: self.fake.last_name(),  # Surname-based
            lambda: f"{self.fake.word().title()}{self.fake.word().title()}",  # Compound word
            lambda: f"{random.choice(['Tech', 'Data', 'Cloud', 'Net', 'Cyber', 'Smart', 'Digital'])}{self.fake.word().title()}",
        ]
        return random.choice(patterns)()
    
    def _generate_email_domain(self, base_name: str) -> str:
        """Generate email domain from company base name."""
        clean_name = ''.join(c.lower() for c in base_name if c.isalnum())
        tlds = ['com', 'net', 'org', 'io', 'co.uk', 'de', 'jp']
        return f"{clean_name}.{random.choice(tlds)}"
    
    def _get_location(self, is_parent: bool = True, parent_location: dict = None) -> dict:
        """Get location details. Child companies near parents, noise random."""
        if is_parent or parent_location is None:
            # Parent or noise: use major cities or faker
            if is_parent and random.random() > 0.3:
                location = random.choice(self.MAJOR_CITIES)
            else:
                location = {
                    "city": self.fake.city(),
                    "state": self.fake.state(),
                    "country": self.fake.country(),
                    "lat": float(self.fake.latitude()),
                    "lon": float(self.fake.longitude())
                }
        else:
            # Child company: near parent (within ~500km)
            lat_offset = random.uniform(-5, 5)  # ~500km range
            lon_offset = random.uniform(-5, 5)
            
            location = {
                "city": self.fake.city(),
                "state": parent_location.get("state", self.fake.state()),
                "country": parent_location["country"],
                "lat": parent_location["lat"] + lat_offset,
                "lon": parent_location["lon"] + lon_offset
            }
        
        return location
    
    def generate_parent_company(self, company_id: str = None) -> Company:
        """Generate a parent company (headquarters)."""
        self.company_counter += 1
        comp_id = company_id or f"PARENT_{self.company_counter:04d}"
        
        base_name = self._generate_base_name()
        prefix = random.choice(self.PREFIXES)
        suffix = random.choice(self.SUFFIXES)
        
        # Build full name
        if prefix:
            full_name = f"{prefix} {base_name}"
        else:
            full_name = base_name
        
        email_domain = self._generate_email_domain(base_name)
        location = self._get_location(is_parent=True)
        
        return Company(
            id=comp_id,
            name=full_name,
            prefix=prefix,
            suffix=suffix,
            street_address=self.fake.street_address(),
            city=location["city"],
            state=location["state"],
            country=location["country"],
            postal_code=self.fake.postcode(),
            latitude=location["lat"],
            longitude=location["lon"],
            email=f"info@{email_domain}",
            email_domain=email_domain,
            phone=self.fake.phone_number(),
            company_type="parent",
            industry=random.choice(self.INDUSTRIES),
            employee_count=random.randint(1000, 50000),
            founded_year=random.randint(1950, 2020)
        )
    
    def generate_child_company(
        self, 
        parent: Company, 
        child_index: int,
        company_id: str = None
    ) -> Company:
        """Generate a child company related to parent."""
        self.company_counter += 1
        comp_id = company_id or f"CHILD_{parent.id}_{child_index:02d}"
        
        # Child naming patterns (related to parent)
        parent_base = parent.name.replace(parent.prefix, "").strip() if parent.prefix else parent.name
        
        patterns = [
            # Geographic variation
            lambda: f"{parent_base} {random.choice(['UK', 'Europe', 'Asia', 'Americas', 'APAC', 'North America'])}",
            # Division/functional
            lambda: f"{parent_base} {random.choice(['Solutions', 'Services', 'Systems', 'Technologies', 'Labs', 'Research'])}",
            # Abbreviated
            lambda: f"{''.join([w[0] for w in parent_base.split()])} {random.choice(['Industries', 'Group', 'Holdings'])}",
            # Regional office
            lambda: f"{parent_base} {self.fake.city()}",
            # Similar but different
            lambda: f"{parent_base.replace('Tech', 'Digital').replace('Corp', 'Company')}",
        ]
        
        child_name = random.choice(patterns)()
        prefix = random.choice([None, parent.prefix]) if random.random() > 0.5 else random.choice(self.PREFIXES)
        suffix = parent.suffix if random.random() > 0.3 else random.choice(self.SUFFIXES)
        
        if prefix and prefix not in child_name:
            full_name = f"{prefix} {child_name}"
        else:
            full_name = child_name
        
        # Email domain: similar to parent or related
        if random.random() > 0.4:
            email_domain = parent.email_domain
        else:
            child_domain = self._generate_email_domain(child_name)
            # Sometimes use subdomain
            if random.random() > 0.5:
                email_domain = f"{child_domain.split('.')[0]}.{parent.email_domain}"
            else:
                email_domain = child_domain
        
        location = self._get_location(is_parent=False, parent_location={
            "city": parent.city,
            "state": parent.state,
            "country": parent.country,
            "lat": parent.latitude,
            "lon": parent.longitude
        })
        
        return Company(
            id=comp_id,
            name=full_name,
            prefix=prefix,
            suffix=suffix,
            street_address=self.fake.street_address(),
            city=location["city"],
            state=location["state"],
            country=location["country"],
            postal_code=self.fake.postcode(),
            latitude=location["lat"],
            longitude=location["lon"],
            email=f"info@{email_domain}",
            email_domain=email_domain,
            phone=self.fake.phone_number(),
            company_type="child",
            industry=parent.industry if random.random() > 0.2 else random.choice(self.INDUSTRIES),
            employee_count=random.randint(50, parent.employee_count // 2),
            founded_year=random.randint(parent.founded_year, 2024)
        )
    
    def generate_noise_company(self, company_id: str = None) -> Company:
        """Generate a noise company with no relationships."""
        self.company_counter += 1
        comp_id = company_id or f"NOISE_{self.company_counter:04d}"
        
        base_name = self._generate_base_name()
        prefix = random.choice(self.PREFIXES)
        suffix = random.choice(self.SUFFIXES)
        
        if prefix:
            full_name = f"{prefix} {base_name}"
        else:
            full_name = base_name
        
        email_domain = self._generate_email_domain(base_name)
        location = self._get_location(is_parent=False, parent_location=None)
        
        return Company(
            id=comp_id,
            name=full_name,
            prefix=prefix,
            suffix=suffix,
            street_address=self.fake.street_address(),
            city=location["city"],
            state=location["state"],
            country=location["country"],
            postal_code=self.fake.postcode(),
            latitude=location["lat"],
            longitude=location["lon"],
            email=f"contact@{email_domain}",
            email_domain=email_domain,
            phone=self.fake.phone_number(),
            company_type="noise",
            industry=random.choice(self.INDUSTRIES),
            employee_count=random.randint(10, 5000),
            founded_year=random.randint(1970, 2024)
        )
