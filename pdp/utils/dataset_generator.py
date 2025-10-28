"""
Dataset Generator for Production Delay Prediction
Generates synthetic production order data for training ML model
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import json

class ProductionDatasetGenerator:
	def __init__(self, n_records=400):
		self.n_records = n_records
		self.random_seed = 42
		np.random.seed(self.random_seed)
		random.seed(self.random_seed)
		
		# Define possible values for categorical features
		self.items = ['ITEM-001', 'ITEM-002', 'ITEM-003', 'ITEM-004', 'ITEM-005', 
					  'ITEM-006', 'ITEM-007', 'ITEM-008', 'ITEM-009', 'ITEM-010']
		self.workstations = ['WS-A', 'WS-B', 'WS-C', 'WS-D', 'WS-E']
		self.shifts = ['Morning', 'Afternoon', 'Night']
		self.priorities = ['Low', 'Medium', 'High', 'Critical']
		
	def generate_dataset(self):
		"""Generate complete synthetic dataset"""
		data = []
		
		for i in range(self.n_records):
			record = self._generate_single_record(i)
			data.append(record)
		
		df = pd.DataFrame(data)
		
		# Generate target variable (delayed or not) based on features
		df['is_delayed'] = self._calculate_delay_label(df)
		
		return df
	
	def _generate_single_record(self, index):
		"""Generate a single production order record"""
		
		# Basic information
		planned_start = datetime.now() + timedelta(days=random.randint(1, 30))
		qty_to_manufacture = random.choice([10, 20, 50, 100, 200, 500, 1000])
		
		# Material availability (percentage of required materials available)
		material_availability = round(random.uniform(40, 100), 2)
		
		# Machine availability (percentage)
		machine_availability = round(random.uniform(50, 100), 2)
		
		# Workstation assignment
		workstation = random.choice(self.workstations)
		
		# Shift capacity (percentage of shift utilized)
		shift_capacity_utilization = round(random.uniform(30, 100), 2)
		
		# Current shift
		current_shift = random.choice(self.shifts)
		
		# Priority
		priority = random.choice(self.priorities)
		
		# Lead time in hours
		lead_time_hours = random.randint(2, 48)
		
		# Number of operations required
		num_operations = random.randint(1, 8)
		
		# Operator experience level (1-10 scale)
		operator_experience = random.randint(1, 10)
		
		# BOM complexity (number of raw materials required)
		bom_complexity = random.randint(2, 20)
		
		# Historical delay rate for this item (percentage)
		historical_delay_rate = round(random.uniform(0, 50), 2)
		
		# Historical delay rate for this workstation
		workstation_delay_rate = round(random.uniform(0, 40), 2)
		
		# Stock level of raw materials (percentage of required stock)
		raw_material_stock_level = round(random.uniform(30, 100), 2)
		
		# Maintenance schedule conflict (binary)
		maintenance_scheduled = random.choice([0, 1])
		
		# Rush order flag
		is_rush_order = 1 if priority in ['High', 'Critical'] else 0
		
		# Previous order completion time deviation (percentage)
		prev_order_deviation = round(random.uniform(-20, 50), 2)
		
		# Current workload (number of active work orders)
		current_workload = random.randint(1, 15)
		
		# Supplier delay risk (percentage)
		supplier_delay_risk = round(random.uniform(0, 40), 2)
		
		# Quality issues in last batch (binary)
		quality_issues_previous = random.choice([0, 1])
		
		# Weekend/holiday impact
		is_weekend_holiday = 1 if planned_start.weekday() >= 5 else 0
		
		# Weather impact risk (for outdoor operations)
		weather_risk = round(random.uniform(0, 30), 2)
		
		# Equipment age (years)
		equipment_age = random.randint(0, 15)
		
		# Inventory turnover rate
		inventory_turnover = round(random.uniform(0.5, 5.0), 2)
		
		# Number of supplier dependencies
		supplier_dependencies = random.randint(1, 8)
		
		record = {
			'work_order_id': f'WO-{index+1:04d}',
			'item_code': random.choice(self.items),
			'planned_start_date': planned_start.strftime('%Y-%m-%d %H:%M:%S'),
			'qty_to_manufacture': qty_to_manufacture,
			'material_availability_pct': material_availability,
			'machine_availability_pct': machine_availability,
			'workstation': workstation,
			'shift_capacity_utilization_pct': shift_capacity_utilization,
			'current_shift': current_shift,
			'priority': priority,
			'lead_time_hours': lead_time_hours,
			'num_operations': num_operations,
			'operator_experience_level': operator_experience,
			'bom_complexity': bom_complexity,
			'historical_item_delay_rate_pct': historical_delay_rate,
			'workstation_delay_rate_pct': workstation_delay_rate,
			'raw_material_stock_level_pct': raw_material_stock_level,
			'maintenance_scheduled': maintenance_scheduled,
			'is_rush_order': is_rush_order,
			'prev_order_time_deviation_pct': prev_order_deviation,
			'current_workload_count': current_workload,
			'supplier_delay_risk_pct': supplier_delay_risk,
			'quality_issues_previous_batch': quality_issues_previous,
			'is_weekend_or_holiday': is_weekend_holiday,
			'weather_risk_pct': weather_risk,
			'equipment_age_years': equipment_age,
			'inventory_turnover_rate': inventory_turnover,
			'supplier_dependencies_count': supplier_dependencies
		}
		
		return record
	
	def _calculate_delay_label(self, df):
		"""
		Calculate delay probability based on business rules
		Returns binary label: 1 for delayed, 0 for on-time
		"""
		delay_scores = np.zeros(len(df))
		
		# Material availability impact (high weight)
		delay_scores += (100 - df['material_availability_pct']) * 0.4
		
		# Machine availability impact
		delay_scores += (100 - df['machine_availability_pct']) * 0.3
		
		# Shift capacity utilization (overutilization causes delays)
		delay_scores += np.where(df['shift_capacity_utilization_pct'] > 85, 
								  (df['shift_capacity_utilization_pct'] - 85) * 0.5, 0)
		
		# Raw material stock level
		delay_scores += (100 - df['raw_material_stock_level_pct']) * 0.3
		
		# Maintenance scheduled
		delay_scores += df['maintenance_scheduled'] * 15
		
		# Rush orders under pressure
		delay_scores += df['is_rush_order'] * 10
		
		# Historical delay patterns
		delay_scores += df['historical_item_delay_rate_pct'] * 0.2
		delay_scores += df['workstation_delay_rate_pct'] * 0.15
		
		# Operator experience (less experience = more delay risk)
		delay_scores += (10 - df['operator_experience_level']) * 2
		
		# BOM complexity
		delay_scores += df['bom_complexity'] * 0.5
		
		# Current workload
		delay_scores += np.where(df['current_workload_count'] > 10, 
								  (df['current_workload_count'] - 10) * 2, 0)
		
		# Supplier risk
		delay_scores += df['supplier_delay_risk_pct'] * 0.25
		
		# Quality issues
		delay_scores += df['quality_issues_previous_batch'] * 12
		
		# Weekend/holiday
		delay_scores += df['is_weekend_or_holiday'] * 8
		
		# Equipment age
		delay_scores += np.where(df['equipment_age_years'] > 10, 
								  (df['equipment_age_years'] - 10) * 1.5, 0)
		
		# Normalize scores to 0-100 range
		delay_scores = np.clip(delay_scores, 0, 100)
		
		# Add some randomness to make it realistic
		noise = np.random.normal(0, 5, len(df))
		delay_scores += noise
		delay_scores = np.clip(delay_scores, 0, 100)
		
		# Convert to binary: >50% probability = delayed
		is_delayed = (delay_scores > 50).astype(int)
		
		# Store the probability score as well
		df['delay_probability_score'] = delay_scores
		
		return is_delayed
	
	def save_dataset(self, filepath='training_data.csv'):
		"""Generate and save dataset to CSV"""
		df = self.generate_dataset()
		df.to_csv(filepath, index=False)
		print(f"Dataset saved to {filepath}")
		print(f"Total records: {len(df)}")
		print(f"Delayed orders: {df['is_delayed'].sum()} ({df['is_delayed'].mean()*100:.1f}%)")
		print(f"On-time orders: {(1-df['is_delayed']).sum()} ({(1-df['is_delayed']).mean()*100:.1f}%)")
		return df
	
	def get_feature_descriptions(self):
		"""Return descriptions of all features"""
		descriptions = {
			'work_order_id': 'Unique identifier for work order',
			'item_code': 'Item being manufactured',
			'planned_start_date': 'Scheduled start date and time',
			'qty_to_manufacture': 'Quantity to be produced',
			'material_availability_pct': 'Percentage of required materials available',
			'machine_availability_pct': 'Machine uptime percentage',
			'workstation': 'Assigned workstation',
			'shift_capacity_utilization_pct': 'How much of shift capacity is used',
			'current_shift': 'Shift timing (Morning/Afternoon/Night)',
			'priority': 'Order priority level',
			'lead_time_hours': 'Expected time to complete',
			'num_operations': 'Number of manufacturing operations',
			'operator_experience_level': 'Operator skill level (1-10)',
			'bom_complexity': 'Number of components in BOM',
			'historical_item_delay_rate_pct': 'Historical delay rate for this item',
			'workstation_delay_rate_pct': 'Historical delay rate for workstation',
			'raw_material_stock_level_pct': 'Current stock level of materials',
			'maintenance_scheduled': 'Whether maintenance is scheduled (0/1)',
			'is_rush_order': 'Rush order flag (0/1)',
			'prev_order_time_deviation_pct': 'Previous order time deviation',
			'current_workload_count': 'Number of active work orders',
			'supplier_delay_risk_pct': 'Risk of supplier delay',
			'quality_issues_previous_batch': 'Quality issues in previous batch (0/1)',
			'is_weekend_or_holiday': 'Planned for weekend/holiday (0/1)',
			'weather_risk_pct': 'Weather-related risk percentage',
			'equipment_age_years': 'Age of equipment in years',
			'inventory_turnover_rate': 'Inventory turnover ratio',
			'supplier_dependencies_count': 'Number of suppliers involved',
			'delay_probability_score': 'Calculated delay probability (0-100)',
			'is_delayed': 'Target variable: 1=Delayed, 0=On-time'
		}
		return descriptions


# Main execution
if __name__ == "__main__":
	# Generate dataset
	generator = ProductionDatasetGenerator(n_records=400)
	df = generator.save_dataset('training_data.csv')
	
	# Display sample records
	print("\nSample records:")
	print(df.head())
	
	# Display feature statistics
	print("\nFeature Statistics:")
	print(df.describe())
	
	# Save feature descriptions
	descriptions = generator.get_feature_descriptions()
	with open('feature_descriptions.json', 'w') as f:
		json.dump(descriptions, f, indent=2)
	print("\nFeature descriptions saved to feature_descriptions.json")