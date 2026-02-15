# Design Document: AI-Based Crop Insurance Claim Verification System

## Overview

The AI-Based Crop Insurance Claim Verification System is a prototype platform built with a modern web architecture consisting of a FastAPI backend, React dashboard frontend, and Python-based ML inference services. The system processes crop insurance claims through an automated AI pipeline that combines computer vision, satellite data analysis, weather integration, and fraud detection to provide decision-support insights for insurance reviewers.

The architecture follows a microservices-inspired design with clear separation between the API layer, business logic, ML inference, and data storage. The system is designed for prototype-scale deployment with simulated external data sources where necessary, focusing on demonstrating the complete verification workflow.

## Architecture

### High-Level Architecture

```
┌─────────────────┐
│  React Dashboard│
│   (Frontend)    │
└────────┬────────┘
         │ HTTPS/REST
         ▼
┌─────────────────┐
│  FastAPI Server │
│   (Backend)     │
└────────┬────────┘
         │
    ┌────┴────┬──────────┬──────────┐
    ▼         ▼          ▼          ▼
┌────────┐ ┌──────┐ ┌────────┐ ┌────────┐
│CV Model│ │NDVI  │ │Weather │ │Fraud   │
│Service │ │Service│ │Service │ │Detector│
└────────┘ └──────┘ └────────┘ └────────┘
         │
         ▼
┌─────────────────┐
│  PostgreSQL DB  │
│  File Storage   │
└─────────────────┘
```

### Technology Stack

- **Frontend**: React with TypeScript, Material-UI components, Leaflet for maps
- **Backend**: FastAPI (Python 3.9+), Pydantic for data validation
- **ML Services**: PyTorch/TensorFlow for CV model, scikit-learn for yield estimation
- **Database**: PostgreSQL for structured data, local file system for images
- **External APIs**: Simulated satellite and weather data providers

### Deployment Model

For the prototype:
- All services run locally or on a single cloud instance
- Docker containers for service isolation
- Shared volume for image storage
- PostgreSQL database for claim records

## Components and Interfaces

### 1. Frontend Dashboard (React)

**Purpose**: Provide insurers with a web interface to view, filter, and analyze claims.

**Key Components**:
- **ClaimListView**: Displays paginated table of all claims with filtering
- **ClaimDetailView**: Shows comprehensive claim information including images, maps, scores
- **MapView**: Geographic visualization of claims using Leaflet
- **StatisticsPanel**: Regional analytics and summary metrics
- **ImageGallery**: Display farmer-submitted crop images with metadata

**API Integration**:
- Fetches claim data via REST endpoints
- Uploads handled through multipart form data
- Real-time status updates via polling (WebSocket optional for future)

**State Management**: React Context API or Redux for claim data caching

### 2. Backend API Service (FastAPI)

**Purpose**: Orchestrate the claim verification pipeline and serve data to the frontend.

**Core Modules**:

#### ClaimController
- Handles HTTP endpoints for claim submission, retrieval, and querying
- Validates incoming requests using Pydantic models
- Triggers the verification pipeline asynchronously

#### VerificationPipeline
- Orchestrates the sequential execution of verification stages
- Manages error handling and fallback logic
- Updates claim status throughout processing

#### ImageProcessor
- Extracts GPS and timestamp metadata from uploaded images
- Validates image format and quality
- Compresses large images while preserving EXIF data
- Stores images to file system with unique identifiers

#### LocationValidator
- Compares image GPS coordinates against insured field location
- Calculates distance using Haversine formula
- Flags location mismatches beyond 500m threshold

### 3. Computer Vision Model Service

**Purpose**: Detect and quantify crop damage from farmer-submitted images.

**Model Architecture**:
- Semantic segmentation model (U-Net or DeepLabV3)
- Pre-trained on crop damage datasets or fine-tuned from ImageNet
- Input: RGB crop images (resized to 512x512)
- Output: Damage severity score (0-100) and segmentation mask

**Inference Pipeline**:
```python
def predict_damage(image_path: str) -> DamageResult:
    # Load and preprocess image
    image = load_image(image_path)
    image_tensor = preprocess(image)
    
    # Run inference
    with torch.no_grad():
        segmentation_mask = model(image_tensor)
    
    # Calculate damage score
    damaged_pixels = count_damaged_regions(segmentation_mask)
    total_pixels = segmentation_mask.size
    damage_score = (damaged_pixels / total_pixels) * 100
    
    return DamageResult(
        score=damage_score,
        confidence=model_confidence,
        mask=segmentation_mask
    )
```

**Model Storage**: Versioned model files stored locally, loaded at service startup

### 4. NDVI Service

**Purpose**: Retrieve and analyze satellite vegetation index data for insured fields.

**Data Sources**:
- Primary: Sentinel-2 satellite data via API (or simulated)
- Fallback: Synthetic NDVI time series generator

**Processing Logic**:
```python
def compute_ndvi_change(field_coords: Coordinates, claim_date: date) -> NDVIResult:
    # Retrieve current period NDVI (30 days before claim)
    current_ndvi = get_ndvi_timeseries(
        field_coords, 
        start=claim_date - timedelta(days=30),
        end=claim_date
    )
    
    # Compute baseline from recent historical data
    baseline_ndvi = get_ndvi_timeseries(
        field_coords,
        start=claim_date - timedelta(days=90),
        end=claim_date - timedelta(days=60)
    )
    
    # Calculate change percentage
    current_avg = mean(current_ndvi)
    baseline_avg = mean(baseline_ndvi)
    ndvi_change = ((current_avg - baseline_avg) / baseline_avg) * 100
    
    return NDVIResult(
        current_value=current_avg,
        baseline_value=baseline_avg,
        change_percentage=ndvi_change,
        data_quality=assess_quality(current_ndvi)
    )
```

**Simulation Mode**: When real satellite data is unavailable, generate synthetic NDVI values with realistic temporal patterns and noise.

### 5. Weather Service

**Purpose**: Retrieve weather data to validate damage claims against meteorological events.

**Data Sources**:
- Primary: OpenWeatherMap API or similar (or simulated)
- Fallback: Synthetic weather event generator

**Data Retrieved**:
- Daily rainfall amounts (mm)
- Temperature extremes (min/max)
- Severe weather events (storms, hail, drought indicators)

**Processing Logic**:
```python
def get_weather_context(field_coords: Coordinates, claim_date: date) -> WeatherContext:
    # Retrieve 14-day weather history
    weather_data = fetch_weather_history(
        field_coords,
        start=claim_date - timedelta(days=14),
        end=claim_date
    )
    
    # Extract relevant features
    total_rainfall = sum(day.rainfall for day in weather_data)
    severe_events = [day for day in weather_data if day.has_severe_event]
    temp_extremes = (min(day.temp_min for day in weather_data),
                     max(day.temp_max for day in weather_data))
    
    return WeatherContext(
        total_rainfall=total_rainfall,
        severe_event_count=len(severe_events),
        temperature_range=temp_extremes,
        drought_indicator=total_rainfall < 10  # mm threshold
    )
```

### 6. Yield Loss Estimator

**Purpose**: Compute estimated yield loss percentage using multi-source data.

**Model Type**: Weighted regression combining multiple features

**Implementation**:
```python
def estimate_yield_loss(
    damage_score: float,
    ndvi_change: float,
    weather_context: WeatherContext,
    crop_type: str
) -> float:
    # Normalize inputs to 0-100 scale
    damage_component = damage_score * 0.40
    
    # NDVI change: negative change indicates damage
    ndvi_component = max(0, -ndvi_change) * 0.30
    
    # Weather severity score
    weather_severity = compute_weather_severity(weather_context)
    weather_component = weather_severity * 0.20
    
    # Crop-specific baseline vulnerability
    crop_baseline = CROP_VULNERABILITY_MAP.get(crop_type, 50)
    crop_component = (crop_baseline / 100) * 10
    
    # Combine components
    yield_loss = min(100, 
        damage_component + 
        ndvi_component + 
        weather_component + 
        crop_component
    )
    
    return yield_loss

def compute_weather_severity(weather: WeatherContext) -> float:
    severity = 0.0
    
    # Rainfall impact
    if weather.total_rainfall > 200:  # Heavy rainfall
        severity += 40
    elif weather.drought_indicator:
        severity += 50
    
    # Severe events
    severity += weather.severe_event_count * 20
    
    return min(100, severity)
```

### 7. Confidence Score Calculator

**Purpose**: Compute a reliability score for the claim assessment.

**Implementation**:
```python
def compute_confidence_score(
    satellite_quality: float,
    cv_confidence: float,
    weather_available: bool,
    location_verified: bool,
    image_quality: float
) -> float:
    # Weighted components
    satellite_component = satellite_quality * 0.25
    cv_component = cv_confidence * 0.25
    weather_component = (100 if weather_available else 0) * 0.20
    location_component = (100 if location_verified else 0) * 0.20
    image_component = image_quality * 0.10
    
    confidence = (
        satellite_component +
        cv_component +
        weather_component +
        location_component +
        image_component
    )
    
    return confidence
```

### 8. Fraud Detection Module

**Purpose**: Flag suspicious claims based on rule-based anomaly detection.

**Detection Rules**:
```python
def detect_fraud_risk(
    location_verified: bool,
    damage_score: float,
    ndvi_change: float,
    weather_context: WeatherContext,
    yield_loss: float
) -> FraudResult:
    fraud_flags = []
    
    # Rule 1: Location mismatch
    if not location_verified:
        fraud_flags.append("LOCATION_MISMATCH")
    
    # Rule 2: High damage without weather events
    if damage_score > 70 and weather_context.severe_event_count == 0:
        fraud_flags.append("DAMAGE_WITHOUT_WEATHER")
    
    # Rule 3: Image-satellite mismatch
    if damage_score > 60 and abs(ndvi_change) < 10:
        fraud_flags.append("IMAGE_SATELLITE_MISMATCH")
    
    # Rule 4: Extreme yield loss
    if yield_loss > 90:
        fraud_flags.append("EXTREME_YIELD_LOSS")
    
    return FraudResult(
        is_flagged=len(fraud_flags) > 0,
        flags=fraud_flags,
        risk_level="HIGH" if len(fraud_flags) >= 2 else "MEDIUM"
    )
```

## Data Models

### Claim
```python
class Claim(BaseModel):
    claim_id: str
    farmer_id: str
    submission_timestamp: datetime
    crop_type: str
    insured_field: FieldLocation
    status: ClaimStatus  # SUBMITTED, PROCESSING, COMPLETE, MANUAL_REVIEW
    
    # Assessment results
    damage_score: Optional[float]
    yield_loss_estimate: Optional[float]
    confidence_score: Optional[float]
    fraud_risk_flag: bool
    fraud_indicators: List[str]
    
    # Supporting data
    uploaded_images: List[ImageRecord]
    ndvi_data: Optional[NDVIResult]
    weather_data: Optional[WeatherContext]
    
    created_at: datetime
    updated_at: datetime
```

### FieldLocation
```python
class FieldLocation(BaseModel):
    latitude: float
    longitude: float
    radius_meters: float = 500  # Acceptable location variance
```

### ImageRecord
```python
class ImageRecord(BaseModel):
    image_id: str
    file_path: str
    gps_coordinates: Optional[Coordinates]
    timestamp: Optional[datetime]
    damage_score: Optional[float]
    quality_score: float
```

### NDVIResult
```python
class NDVIResult(BaseModel):
    current_value: float
    baseline_value: float
    change_percentage: float
    data_quality: float  # 0-100
    source: str  # "SATELLITE" or "SIMULATED"
```

### WeatherContext
```python
class WeatherContext(BaseModel):
    total_rainfall: float  # mm
    severe_event_count: int
    temperature_range: Tuple[float, float]
    drought_indicator: bool
    data_source: str  # "API" or "SIMULATED"
```

### Database Schema

**claims table**:
```sql
CREATE TABLE claims (
    claim_id VARCHAR(50) PRIMARY KEY,
    farmer_id VARCHAR(50) NOT NULL,
    submission_timestamp TIMESTAMP NOT NULL,
    crop_type VARCHAR(50) NOT NULL,
    field_latitude DECIMAL(10, 8) NOT NULL,
    field_longitude DECIMAL(11, 8) NOT NULL,
    status VARCHAR(20) NOT NULL,
    damage_score DECIMAL(5, 2),
    yield_loss_estimate DECIMAL(5, 2),
    confidence_score DECIMAL(5, 2),
    fraud_risk_flag BOOLEAN DEFAULT FALSE,
    fraud_indicators TEXT[],
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**images table**:
```sql
CREATE TABLE images (
    image_id VARCHAR(50) PRIMARY KEY,
    claim_id VARCHAR(50) REFERENCES claims(claim_id),
    file_path VARCHAR(255) NOT NULL,
    gps_latitude DECIMAL(10, 8),
    gps_longitude DECIMAL(11, 8),
    capture_timestamp TIMESTAMP,
    damage_score DECIMAL(5, 2),
    quality_score DECIMAL(5, 2),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**ndvi_data table**:
```sql
CREATE TABLE ndvi_data (
    ndvi_id SERIAL PRIMARY KEY,
    claim_id VARCHAR(50) REFERENCES claims(claim_id),
    current_value DECIMAL(5, 3),
    baseline_value DECIMAL(5, 3),
    change_percentage DECIMAL(6, 2),
    data_quality DECIMAL(5, 2),
    source VARCHAR(20),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**weather_data table**:
```sql
CREATE TABLE weather_data (
    weather_id SERIAL PRIMARY KEY,
    claim_id VARCHAR(50) REFERENCES claims(claim_id),
    total_rainfall DECIMAL(6, 2),
    severe_event_count INTEGER,
    temp_min DECIMAL(5, 2),
    temp_max DECIMAL(5, 2),
    drought_indicator BOOLEAN,
    data_source VARCHAR(20),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

## API Structure

### REST Endpoints

#### POST /api/claims
Submit a new crop insurance claim with images.

**Request**:
```json
{
  "farmer_id": "F12345",
  "crop_type": "wheat",
  "insured_field": {
    "latitude": 28.6139,
    "longitude": 77.2090
  },
  "images": ["<multipart file uploads>"]
}
```

**Response**:
```json
{
  "claim_id": "CLM-2024-001",
  "status": "PROCESSING",
  "message": "Claim submitted successfully"
}
```

#### GET /api/claims/{claim_id}
Retrieve detailed claim assessment results.

**Response**:
```json
{
  "claim_id": "CLM-2024-001",
  "farmer_id": "F12345",
  "status": "COMPLETE",
  "damage_score": 65.3,
  "yield_loss_estimate": 58.7,
  "confidence_score": 78.5,
  "fraud_risk_flag": false,
  "fraud_indicators": [],
  "uploaded_images": [...],
  "ndvi_data": {...},
  "weather_data": {...}
}
```

#### GET /api/claims
Query claims with filtering.

**Query Parameters**:
- `farmer_id`: Filter by farmer
- `start_date`, `end_date`: Date range filter
- `fraud_flagged`: Boolean filter
- `min_confidence`: Minimum confidence score
- `status`: Claim status filter

**Response**: Array of claim summaries

#### GET /api/claims/{claim_id}/images/{image_id}
Retrieve a specific image file.

**Response**: Image file (JPEG/PNG)

#### GET /api/statistics
Retrieve regional claim statistics.

**Response**:
```json
{
  "total_claims": 150,
  "average_damage_score": 52.3,
  "fraud_flag_percentage": 8.5,
  "claims_by_crop_type": {...},
  "geographic_distribution": [...]
}
```

#### POST /api/admin/models/deploy
Deploy a new CV model version (admin only).

**Request**:
```json
{
  "model_version": "v2.1",
  "model_path": "/models/cv_model_v2.1.pth"
}
```

## Error Handling

### Error Response Format
```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "GPS metadata missing from uploaded image",
    "details": {
      "image_index": 2,
      "field": "gps_coordinates"
    }
  }
}
```

### Error Categories

1. **Validation Errors** (HTTP 400)
   - Missing required fields
   - Invalid image format
   - Missing GPS/timestamp metadata

2. **Processing Errors** (HTTP 500)
   - ML model inference failure
   - External API timeout
   - Database connection error

3. **Not Found Errors** (HTTP 404)
   - Claim ID not found
   - Image not found

### Retry Logic

For external API calls (satellite, weather):
```python
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(RequestException)
)
def fetch_external_data(url: str) -> dict:
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.json()
```

### Graceful Degradation

When components fail:
- NDVI service failure → Use simulated data, mark claim for manual review
- Weather service failure → Proceed without weather component, reduce confidence score
- CV model failure → Mark claim for manual review, log error
- Database failure → Return HTTP 503, queue claim for retry

## Testing Strategy

The system requires comprehensive testing at multiple levels to ensure correctness, reliability, and performance. We will employ both unit testing and property-based testing to achieve thorough coverage.

### Unit Testing

Unit tests validate specific examples, edge cases, and integration points:

**Focus Areas**:
- API endpoint request/response handling
- Database CRUD operations
- Image metadata extraction edge cases
- Error handling and fallback logic
- Component integration points

**Example Unit Tests**:
- Test claim submission with valid data returns 200
- Test claim submission with missing GPS metadata returns 400
- Test location validator with coordinates exactly 500m apart
- Test NDVI service fallback to simulation when API fails
- Test fraud detector flags high damage without weather events

**Testing Framework**: pytest for Python backend, Jest for React frontend

### Property-Based Testing

Property tests validate universal correctness properties across all inputs using randomized test data generation.

**Testing Library**: Hypothesis (Python) for backend services

**Test Configuration**: Minimum 100 iterations per property test to ensure comprehensive input coverage

**Property Test Tagging**: Each test must reference its design property
```python
# Feature: crop-insurance-verification, Property 1: Location validation distance calculation
@given(...)
def test_property_1(...):
    ...
```


## Correctness Properties

A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.

### Property 1: Image Metadata Validation Completeness

*For any* uploaded crop image, the system should validate both GPS coordinates and timestamp metadata, and reject the image with a descriptive error message if either is missing or invalid.

**Validates: Requirements 1.1, 1.2, 1.3**

### Property 2: Minimum Image Count Enforcement

*For any* claim submission, if the number of uploaded images is less than 3, the system should reject the submission with an appropriate error message.

**Validates: Requirements 1.4**

### Property 3: Image Format Support

*For any* uploaded file, the system should accept JPEG and PNG formats and reject all other formats with a descriptive error message.

**Validates: Requirements 1.5**

### Property 4: Metadata Extraction Round-Trip

*For any* valid image with GPS and timestamp metadata, after upload and storage, retrieving the image record should return GPS coordinates and timestamp that match the original metadata within acceptable precision (GPS: 0.0001 degrees, timestamp: 1 second).

**Validates: Requirements 1.6**

### Property 5: Location Distance Calculation Accuracy

*For any* pair of GPS coordinates (image location and insured field), the calculated distance should match the Haversine formula result within 1 meter of precision, and this distance should be stored with the claim.

**Validates: Requirements 2.1, 2.4**

### Property 6: Location Verification Threshold

*For any* image GPS coordinates and insured field location, if the distance exceeds 500 meters, the system should flag a location mismatch warning; if within 500 meters, the system should mark location verification as passed.

**Validates: Requirements 2.2, 2.3**

### Property 7: NDVI Date Range Correctness

*For any* claim submission date, the system should retrieve NDVI data for exactly the 30-day period preceding the claim date, and compute a baseline from historical or simulated data.

**Validates: Requirements 3.1, 3.2**

### Property 8: NDVI Change Calculation

*For any* pair of NDVI values (current and baseline), the computed change percentage should equal ((current - baseline) / baseline) * 100, with proper handling of zero baseline values.

**Validates: Requirements 3.3**

### Property 9: NDVI Fallback to Simulation

*For any* claim where satellite NDVI data retrieval fails, the system should use simulated NDVI values and mark the data source as "SIMULATED" in the stored record.

**Validates: Requirements 3.4**

### Property 10: Damage Score Range Bounds

*For any* crop image processed by the CV model, the output damage score should be within the range [0, 100], where 0 represents no damage and 100 represents complete destruction.

**Validates: Requirements 4.2**

### Property 11: Damage Score Averaging

*For any* claim with multiple images, the aggregated damage score should equal the arithmetic mean of all individual image damage scores, excluding any images that failed processing.

**Validates: Requirements 4.3**

### Property 12: CV Model Failure Graceful Degradation

*For any* image that causes CV model inference to fail, the system should log the error, exclude that image from damage score calculation, and continue processing remaining images without failing the entire claim.

**Validates: Requirements 4.5**

### Property 13: Weather Data Date Range Correctness

*For any* claim submission date, the system should retrieve weather data for exactly the 14-day period preceding the claim date, extracting rainfall, temperature extremes, and severe weather events.

**Validates: Requirements 5.1, 5.2**

### Property 14: Weather Data Fallback Handling

*For any* claim where weather data retrieval fails, the system should log the error, proceed with claim processing using available data, and mark weather data as unavailable in the confidence score calculation.

**Validates: Requirements 5.4**

### Property 15: Yield Loss Estimation Range Bounds

*For any* combination of damage score, NDVI change, weather conditions, and crop type, the computed yield loss estimate should be within the range [0, 100] representing a percentage.

**Validates: Requirements 6.2**

### Property 16: Yield Loss Weighted Formula

*For any* claim with complete data, the yield loss estimate should be computed using the weighted formula: (damage_score × 0.40) + (ndvi_component × 0.30) + (weather_severity × 0.20) + (crop_baseline × 0.10), capped at 100.

**Validates: Requirements 6.3**

### Property 17: Confidence Score Range Bounds

*For any* completed claim assessment, the confidence score should be within the range [0, 100].

**Validates: Requirements 7.1**

### Property 18: Confidence Score Weighted Formula

*For any* claim assessment, the confidence score should be computed using the weighted formula: (satellite_quality × 0.25) + (cv_confidence × 0.25) + (weather_availability × 0.20) + (location_verified × 0.20) + (image_quality × 0.10).

**Validates: Requirements 7.2**

### Property 19: Low Confidence Manual Review Flag

*For any* claim with a confidence score below 60, the system should flag the claim for mandatory manual review.

**Validates: Requirements 7.3**

### Property 20: Fraud Detection Rule Application

*For any* claim, the fraud risk flag should be set to true if any of the following conditions are met: (1) location verification fails, (2) damage score exceeds 70 with no severe weather events, (3) damage score exceeds 60 with NDVI change less than 10%, or (4) yield loss estimate exceeds 90%. Otherwise, the flag should be false.

**Validates: Requirements 8.1, 8.2, 8.3, 8.4, 8.5**

### Property 21: Fraud Indicator Storage

*For any* claim flagged for fraud risk, the stored fraud indicators list should contain exactly the fraud rule identifiers that were triggered during detection.

**Validates: Requirements 8.6**

### Property 22: Dashboard Claim List Completeness

*For any* set of claims in the system, the dashboard claim list should display all claims with all required fields: claim ID, farmer name, submission date, damage score, confidence score, and fraud risk flag.

**Validates: Requirements 9.1**

### Property 23: Dashboard Filter Correctness

*For any* filter criteria (date range, fraud risk status, confidence threshold), the dashboard should display only claims that match all applied filter conditions.

**Validates: Requirements 9.3**

### Property 24: Dashboard Statistics Calculation

*For any* set of claims, the regional statistics should correctly compute: total claim count, average damage score (mean of all damage scores), and fraud flag percentage (count of flagged claims / total claims × 100).

**Validates: Requirements 9.5**

### Property 25: CSV Export Round-Trip

*For any* set of claims displayed on the dashboard, exporting to CSV and parsing the CSV should produce claim data that matches the original displayed data for all exported fields.

**Validates: Requirements 9.6**

### Property 26: Pipeline Execution Order

*For any* submitted claim, the processing pipeline should execute stages in the specified order: evidence validation → location verification → satellite data retrieval → damage detection → weather data integration → yield loss estimation → confidence scoring → fraud detection, with each stage completing before the next begins.

**Validates: Requirements 10.1**

### Property 27: Pipeline Stage Failure Resilience

*For any* pipeline stage that fails, the system should log the error, mark the claim for manual review, and attempt to continue processing subsequent stages where dependencies allow.

**Validates: Requirements 10.2**

### Property 28: Pipeline Completion Status Update

*For any* claim that completes processing (successfully or with errors), the system should update the claim status to "Assessment Complete" and make all computed results available via the dashboard and API.

**Validates: Requirements 10.4**

### Property 29: Claim Data Persistence Integrity

*For any* claim submission with all associated data (images, metadata, assessment results), storing the claim and subsequently retrieving it by claim ID should return data that matches the original submission and computed results.

**Validates: Requirements 11.1, 11.2, 11.3**

### Property 30: API Claim Submission Round-Trip

*For any* valid claim submission via the REST API (with farmer ID, crop type, field coordinates, and images), the API should return a claim ID, and retrieving that claim ID should return assessment results in JSON format containing all submitted and computed data.

**Validates: Requirements 12.1, 12.2, 12.6**

### Property 31: API Query Filter Correctness

*For any* query parameters (farmer ID, date range, status), the API should return only claims that match all specified criteria.

**Validates: Requirements 12.3**

### Property 32: API Error Response Format

*For any* malformed API request, the system should return HTTP 400 with a JSON error response containing an error code and descriptive message. For unauthorized requests, the system should return HTTP 401.

**Validates: Requirements 12.4, 12.5**

### Property 33: Image Compression Metadata Preservation

*For any* uploaded image exceeding 10MB, after compression, the GPS coordinates and timestamp metadata should match the original metadata within acceptable precision (GPS: 0.0001 degrees, timestamp: 1 second).

**Validates: Requirements 13.2**

### Property 34: Error Logging Completeness

*For any* system error in any component, the error log should contain an entry with timestamp, component name, error type, and stack trace.

**Validates: Requirements 14.1**

### Property 35: External API Retry Logic

*For any* external API call that fails, the system should retry exactly 3 times with exponential backoff before logging a final failure.

**Validates: Requirements 14.2**

### Property 36: Log File Categorization

*For any* error event, the error should be logged to the correct category file: application errors to application log, API errors to API log, and model inference errors to model log.

**Validates: Requirements 14.3**

### Property 37: Model Version Deployment

*For any* newly trained CV model, after deployment, subsequent damage detection requests should use the new model version, and the system should maintain a version history entry with the model version identifier and performance metrics.

**Validates: Requirements 15.3, 15.4**

### Property 38: Model Training Reproducibility Logging

*For any* model retraining session, the system should log training parameters (learning rate, epochs, batch size) and dataset statistics (total images, train/test split, class distribution) to enable reproducibility.

**Validates: Requirements 15.5**


### Testing Implementation Strategy

#### Unit Testing Approach

Unit tests will focus on:

1. **API Endpoint Testing**
   - Test each REST endpoint with valid inputs
   - Test error responses for invalid inputs
   - Test authentication and authorization
   - Example: Test POST /api/claims with missing farmer_id returns 400

2. **Component Integration Testing**
   - Test interactions between pipeline stages
   - Test database CRUD operations
   - Test file storage and retrieval
   - Example: Test that claim submission triggers all pipeline stages

3. **Edge Case Testing**
   - Test boundary conditions (exactly 3 images, exactly 500m distance)
   - Test empty/null inputs
   - Test extreme values (damage score = 0, damage score = 100)
   - Example: Test NDVI calculation with zero baseline value

4. **Error Handling Testing**
   - Test each component's error handling
   - Test retry logic with mocked failures
   - Test graceful degradation scenarios
   - Example: Test CV model failure doesn't crash the pipeline

**Testing Frameworks**:
- Backend: pytest with pytest-asyncio for async tests
- Frontend: Jest and React Testing Library
- API Testing: pytest with httpx for async HTTP testing

**Test Organization**:
```
tests/
├── unit/
│   ├── test_image_processor.py
│   ├── test_location_validator.py
│   ├── test_cv_model_service.py
│   ├── test_ndvi_service.py
│   ├── test_weather_service.py
│   ├── test_yield_estimator.py
│   ├── test_confidence_calculator.py
│   └── test_fraud_detector.py
├── integration/
│   ├── test_claim_pipeline.py
│   ├── test_api_endpoints.py
│   └── test_database_operations.py
└── property/
    └── test_properties.py
```

#### Property-Based Testing Approach

Property tests will validate universal correctness properties using Hypothesis for randomized input generation.

**Configuration**:
- Minimum 100 iterations per property test
- Hypothesis settings: `@settings(max_examples=100, deadline=None)`
- Each test tagged with feature name and property number

**Property Test Structure**:
```python
from hypothesis import given, strategies as st, settings

# Feature: crop-insurance-verification, Property 5: Location distance calculation accuracy
@settings(max_examples=100)
@given(
    lat1=st.floats(min_value=-90, max_value=90),
    lon1=st.floats(min_value=-180, max_value=180),
    lat2=st.floats(min_value=-90, max_value=90),
    lon2=st.floats(min_value=-180, max_value=180)
)
def test_property_5_location_distance_accuracy(lat1, lon1, lat2, lon2):
    """For any pair of GPS coordinates, calculated distance should match Haversine formula."""
    coords1 = Coordinates(latitude=lat1, longitude=lon1)
    coords2 = Coordinates(latitude=lat2, longitude=lon2)
    
    calculated_distance = location_validator.calculate_distance(coords1, coords2)
    expected_distance = haversine_reference(coords1, coords2)
    
    assert abs(calculated_distance - expected_distance) < 1.0  # Within 1 meter
```

**Custom Hypothesis Strategies**:
```python
# Strategy for generating valid claim data
@st.composite
def claim_data_strategy(draw):
    return ClaimData(
        farmer_id=draw(st.text(min_size=5, max_size=10)),
        crop_type=draw(st.sampled_from(['wheat', 'rice', 'corn', 'soybean'])),
        field_location=draw(coordinates_strategy()),
        images=draw(st.lists(image_strategy(), min_size=3, max_size=10))
    )

# Strategy for generating GPS coordinates
@st.composite
def coordinates_strategy(draw):
    return Coordinates(
        latitude=draw(st.floats(min_value=-90, max_value=90)),
        longitude=draw(st.floats(min_value=-180, max_value=180))
    )

# Strategy for generating NDVI values
@st.composite
def ndvi_strategy(draw):
    return draw(st.floats(min_value=-1.0, max_value=1.0))
```

**Property Test Coverage**:

Each of the 38 correctness properties will have a corresponding property-based test:
- Properties 1-9: Image and location validation
- Properties 10-14: Damage detection and weather integration
- Properties 15-19: Yield loss and confidence scoring
- Properties 20-21: Fraud detection
- Properties 22-25: Dashboard functionality
- Properties 26-28: Pipeline execution
- Properties 29-32: Data persistence and API
- Properties 33-38: Error handling and model management

**Example Property Tests**:

```python
# Feature: crop-insurance-verification, Property 10: Damage score range bounds
@settings(max_examples=100)
@given(image=image_strategy())
def test_property_10_damage_score_bounds(image):
    """For any crop image, damage score should be in [0, 100]."""
    result = cv_model_service.predict_damage(image)
    assert 0 <= result.score <= 100

# Feature: crop-insurance-verification, Property 16: Yield loss weighted formula
@settings(max_examples=100)
@given(
    damage_score=st.floats(min_value=0, max_value=100),
    ndvi_change=st.floats(min_value=-100, max_value=100),
    weather_severity=st.floats(min_value=0, max_value=100),
    crop_baseline=st.floats(min_value=0, max_value=100)
)
def test_property_16_yield_loss_formula(damage_score, ndvi_change, weather_severity, crop_baseline):
    """For any inputs, yield loss should follow weighted formula."""
    result = yield_estimator.estimate_yield_loss(
        damage_score, ndvi_change, weather_severity, crop_baseline
    )
    
    expected = min(100, 
        damage_score * 0.40 +
        max(0, -ndvi_change) * 0.30 +
        weather_severity * 0.20 +
        (crop_baseline / 100) * 10
    )
    
    assert abs(result - expected) < 0.01  # Floating point tolerance

# Feature: crop-insurance-verification, Property 20: Fraud detection rule application
@settings(max_examples=100)
@given(
    location_verified=st.booleans(),
    damage_score=st.floats(min_value=0, max_value=100),
    ndvi_change=st.floats(min_value=-100, max_value=100),
    severe_event_count=st.integers(min_value=0, max_value=10),
    yield_loss=st.floats(min_value=0, max_value=100)
)
def test_property_20_fraud_detection_rules(location_verified, damage_score, ndvi_change, severe_event_count, yield_loss):
    """For any claim data, fraud flag should be set according to detection rules."""
    weather = WeatherContext(severe_event_count=severe_event_count)
    result = fraud_detector.detect_fraud_risk(
        location_verified, damage_score, ndvi_change, weather, yield_loss
    )
    
    should_flag = (
        not location_verified or
        (damage_score > 70 and severe_event_count == 0) or
        (damage_score > 60 and abs(ndvi_change) < 10) or
        yield_loss > 90
    )
    
    assert result.is_flagged == should_flag
```

#### Test Data Management

**Mock Data**:
- Mock satellite API responses with realistic NDVI time series
- Mock weather API responses with varied weather patterns
- Mock CV model for fast unit testing (deterministic outputs)
- Use real CV model for integration and property tests

**Test Fixtures**:
```python
@pytest.fixture
def sample_claim_data():
    return ClaimData(
        farmer_id="F12345",
        crop_type="wheat",
        field_location=Coordinates(latitude=28.6139, longitude=77.2090),
        images=[create_test_image_with_metadata() for _ in range(3)]
    )

@pytest.fixture
def mock_ndvi_service():
    service = Mock(spec=NDVIService)
    service.compute_ndvi_change.return_value = NDVIResult(
        current_value=0.6,
        baseline_value=0.8,
        change_percentage=-25.0,
        data_quality=85.0,
        source="SIMULATED"
    )
    return service
```

#### Continuous Integration 

**CI Pipeline**:
1. Run unit tests on every commit
2. Run property tests on every pull request
3. Run integration tests before merge
4. Generate coverage reports (target: 80% code coverage)
5. Run linting and type checking (mypy for Python)

**Test Execution Time**:
- Unit tests: < 2 minutes
- Property tests: < 10 minutes (100 iterations × 38 properties)
- Integration tests: < 5 minutes
- Total CI time: < 20 minutes

