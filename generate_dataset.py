"""
===============================================================================
COVID-19 Dataset Generator
===============================================================================
Generates a realistic synthetic patient-level COVID-19 dataset for analysis.
Run this script once to create 'covid19_patient_data.csv'.
===============================================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_covid_dataset(n_patients=500, seed=42):
    """
    Generate a synthetic COVID-19 patient-level dataset.
    
    Parameters:
    -----------
    n_patients : int
        Number of patient records to generate (default: 500)
    seed : int
        Random seed for reproducibility
    
    Returns:
    --------
    pd.DataFrame
        DataFrame containing synthetic patient data
    """
    np.random.seed(seed)
    random.seed(seed)
    
    # --- Configuration ---
    countries = ['South Korea', 'China', 'Japan', 'India', 'USA', 'Italy', 'Germany']
    regions = {
        'South Korea': ['Seoul', 'Busan', 'Daegu', 'Incheon', 'Gwangju'],
        'China': ['Wuhan', 'Beijing', 'Shanghai', 'Guangzhou', 'Shenzhen'],
        'Japan': ['Tokyo', 'Osaka', 'Yokohama', 'Nagoya', 'Sapporo'],
        'India': ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata'],
        'USA': ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix'],
        'Italy': ['Rome', 'Milan', 'Naples', 'Turin', 'Florence'],
        'Germany': ['Berlin', 'Munich', 'Hamburg', 'Frankfurt', 'Cologne']
    }
    
    infection_reasons = [
        'visit to Wuhan', 'contact with patient', 'overseas inflow',
        'community spread', 'unknown', 'hospital visit',
        'group gathering', 'workplace exposure'
    ]
    
    groups = [
        'Shincheonji Church', 'Itaewon Club', 'Hospital cluster',
        'Family cluster', 'Workplace cluster', 'Travel group',
        'Community cluster', None
    ]
    
    states = ['released', 'isolated', 'deceased']
    state_weights = [0.55, 0.30, 0.15]  # Realistic distribution
    
    # --- Generate Records ---
    records = []
    
    # Base date for confirmed cases (Jan 20, 2020 to June 30, 2020)
    start_date = datetime(2020, 1, 20)
    end_date = datetime(2020, 6, 30)
    date_range_days = (end_date - start_date).days
    
    for i in range(1, n_patients + 1):
        # Basic demographics
        sex = random.choice(['male', 'female'])
        birth_year = np.random.randint(1940, 2010)
        age = 2020 - birth_year
        
        # Location
        country = random.choices(countries, weights=[30, 25, 10, 10, 10, 8, 7])[0]
        region = random.choice(regions[country])
        
        # Infection details
        infection_reason = random.choices(
            infection_reasons,
            weights=[10, 25, 15, 20, 15, 5, 5, 5]
        )[0]
        infection_order = random.choices([1, 2, 3, 4, 5], weights=[40, 30, 15, 10, 5])[0]
        
        # Infected by (some patients have no known source)
        infected_by = random.choice([None, np.random.randint(1, max(i, 2))])
        
        # Contact number (right-skewed distribution)
        contact_number = max(0, int(np.random.exponential(scale=15)))
        
        # Group info (many patients have no group)
        group = random.choices(
            groups,
            weights=[10, 8, 12, 15, 10, 5, 10, 30]
        )[0]
        
        # Dates
        confirmed_offset = np.random.randint(0, date_range_days)
        confirmed_date = start_date + timedelta(days=confirmed_offset)
        
        # State with age-adjusted mortality
        if age > 70:
            patient_state_weights = [0.40, 0.25, 0.35]
        elif age > 50:
            patient_state_weights = [0.50, 0.30, 0.20]
        else:
            patient_state_weights = [0.65, 0.28, 0.07]
        
        state = random.choices(states, weights=patient_state_weights)[0]
        
        # Recovery / death dates based on state
        released_date = None
        deceased_date = None
        
        if state == 'released':
            # Recovery time: 7 to 45 days, influenced by age
            base_recovery = np.random.randint(7, 30)
            age_factor = max(0, (age - 30) * 0.3)
            recovery_days = int(base_recovery + age_factor + np.random.normal(0, 3))
            recovery_days = max(5, min(recovery_days, 60))
            released_date = confirmed_date + timedelta(days=recovery_days)
        elif state == 'deceased':
            # Time to death: 5 to 40 days
            death_days = np.random.randint(5, 40)
            deceased_date = confirmed_date + timedelta(days=death_days)
        # 'isolated' patients have neither date
        
        # Introduce some missing values realistically
        if random.random() < 0.08:
            infection_reason = None
        if random.random() < 0.15:
            contact_number = None
        if random.random() < 0.10:
            infected_by = None
        if random.random() < 0.05:
            birth_year = None
        
        records.append({
            'id': i,
            'sex': sex,
            'birth_year': birth_year,
            'country': country,
            'region': region,
            'group': group,
            'infection_reason': infection_reason,
            'infection_order': infection_order,
            'infected_by': infected_by,
            'contact_number': contact_number,
            'confirmed_date': confirmed_date.strftime('%Y-%m-%d') if confirmed_date else None,
            'released_date': released_date.strftime('%Y-%m-%d') if released_date else None,
            'deceased_date': deceased_date.strftime('%Y-%m-%d') if deceased_date else None,
            'state': state
        })
    
    df = pd.DataFrame(records)
    return df


if __name__ == '__main__':
    print("=" * 60)
    print("  COVID-19 Synthetic Dataset Generator")
    print("=" * 60)
    
    df = generate_covid_dataset(n_patients=500)
    
    # Save to CSV
    output_file = 'covid19_patient_data.csv'
    df.to_csv(output_file, index=False)
    
    print(f"\n✅ Dataset generated successfully!")
    print(f"📁 Saved to: {output_file}")
    print(f"📊 Total records: {len(df)}")
    print(f"\n--- Dataset Preview ---")
    print(df.head(10).to_string())
    print(f"\n--- Column Info ---")
    print(f"Columns: {list(df.columns)}")
    print(f"Shape: {df.shape}")
    print(f"\n--- Missing Values ---")
    print(df.isnull().sum())
    print(f"\n--- State Distribution ---")
    print(df['state'].value_counts())
