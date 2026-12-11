# Freight Rate Prediction Model

A machine learning solution for predicting freight load rates using advanced regression techniques and comprehensive feature engineering.

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Methodology](#methodology)
- [Model Performance](#model-performance)
- [Results](#results)
- [Contributing](#contributing)
- [Author](#author)
- [License](#license)

---

## Project Overview

This project builds a predictive model to estimate freight rates for transportation loads based on route characteristics, equipment type, load weight, and market conditions.

**Key Features:**
- Comprehensive exploratory data analysis (EDA)
- Robust data preprocessing and cleaning
- Advanced feature engineering with temporal and interaction features
- Multiple model training and evaluation
- Hyperparameter tuning for optimal performance
- Production-ready inference pipeline
- Automated validation and scoring

**Business Context:**
Freight pricing is dynamic and depends on multiple factors including distance, equipment type, load weight, market conditions, and temporal patterns. This model captures these relationships to provide accurate rate predictions.

---

## Dataset

### Training Data (`data/train_test.csv`)
- **Size:** 48,000 freight loads
- **Date Range:** January 2025 - November 2025
- **Features:** 11 input features + 1 target variable

### Validation Data (`data/validation.csv`)
- **Size:** 12,000 freight loads (without rates)
- **Features:** 11 input features (same as training)

### December Reference Data (`data/december_chart_inputs.csv`)
- **Size:** 31 rows (one per day in December 2025)
- **Purpose:** Fixed-route analysis for model validation
- **Fixed Parameters:** Lexington → Fort Wayne, 360 miles, Dry Van, 32,000 lbs

### Features Description

| Feature | Type | Description |
|---------|------|-------------|
| **pickup** | Categorical | Pickup city name |
| **delivery** | Categorical | Delivery city name |
| **distance** | Numeric | Route distance in miles |
| **equipment** | Categorical | Equipment type (Dry Van, Reefer, Flatbed) |
| **weight** | Numeric | Load weight in pounds |
| **date** | Date | Load date |
| **market_index** | Numeric | Market capacity index (0-1 scale) |
| **quote_signal** | Numeric | Pricing signal/demand indicator |
| **pickup_lat** | Numeric | Pickup latitude |
| **pickup_lo** | Numeric | Pickup longitude |
| **delivery_lat** | Numeric | Delivery latitude |
| **delivery_lon** | Numeric | Delivery longitude |

### Target Variable

| Variable | Type | Range | Description |
|----------|------|-------|-------------|
| **posted_rate** | Numeric | \$300 - \$4,800 | Freight rate in USD |

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip or conda package manager
- Virtual environment (recommended)

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/load-prediction-assessment.git
cd load-prediction-assessment