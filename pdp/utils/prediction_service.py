import frappe
import json
import sys
import os
from datetime import datetime

# Add the current directory to Python path to import your ML modules
sys.path.append(os.path.dirname(__file__))

try:
	from ml_model import ProductionDelayPredictor
	ML_AVAILABLE = True
except ImportError as e:
	ML_AVAILABLE = False
	print(f"ML model import failed: {e}")

class PredictionService:
	def __init__(self):
		self.predictor = None
		self.model_loaded = False
		
	def load_model(self):
		"""Load the trained ML model"""
		try:
			if not ML_AVAILABLE:
				frappe.throw("ML dependencies not available. Please install scikit-learn, pandas, numpy")
			
			# Fix the model path
			current_dir = os.path.dirname(os.path.abspath(__file__))
			model_path = os.path.join(current_dir, 'production_delay_model.pkl')
			
			frappe.logger().info(f"Looking for model at: {model_path}")
			
			if not os.path.exists(model_path):
				frappe.throw(f"Model file not found at {model_path}")
			
			self.predictor = ProductionDelayPredictor()
			self.predictor.load_model(model_path)
			self.model_loaded = True
			frappe.logger().info("ML model loaded successfully")
			
		except Exception as e:
			frappe.logger().error(f"Failed to load ML model: {str(e)}")
			self.model_loaded = False
	
	def extract_features_from_work_order(self, work_order):
		"""Extract features from Work Order for prediction"""
		try:
			# Get basic work order data
			features = {
				'item_code': work_order.production_item,
				'qty_to_manufacture': work_order.qty,
				'planned_start_date': work_order.planned_start_date.isoformat() if work_order.planned_start_date else None,
			}
			
			# Get BOM complexity
			bom_complexity = self._get_bom_complexity(work_order.bom_no)
			features['bom_complexity'] = bom_complexity
			
			# Get material availability
			material_availability = self._calculate_material_availability(work_order.name)
			features['material_availability_pct'] = material_availability
			
			# Simulate other features (in real implementation, you'd get these from other doctypes)
			features.update(self._get_simulated_features(work_order))
			
			return features
			
		except Exception as e:
			frappe.logger().error(f"Error extracting features: {str(e)}")
			return {}
	
	def _get_bom_complexity(self, bom_no):
		"""Calculate BOM complexity based on number of items"""
		try:
			if bom_no:
				bom_items = frappe.db.count('BOM Item', {'parent': bom_no})
				return bom_items
			return 5  # Default
		except:
			return 5
	
	def _calculate_material_availability(self, work_order_name):
		"""Calculate material availability percentage"""
		try:
			# Get required items from work order
			required_items = frappe.get_all('Work Order Item', 
				filters={'parent': work_order_name},
				fields=['item_code', 'required_qty']
			)
			
			if not required_items:
				return 100.0
			
			total_availability = 0
			items_count = len(required_items)
			
			for item in required_items:
				# Check stock for each item
				stock_data = frappe.db.sql("""
					SELECT SUM(actual_qty) as available_qty
					FROM `tabBin` 
					WHERE item_code = %s
				""", item['item_code'], as_dict=True)
				
				available_qty = stock_data[0]['available_qty'] or 0
				required_qty = item['required_qty'] or 0
				
				if required_qty > 0:
					item_availability = min(100, (available_qty / required_qty) * 100)
					total_availability += item_availability
			
			return round(total_availability / items_count, 2) if items_count > 0 else 100.0
			
		except Exception as e:
			frappe.logger().error(f"Error calculating material availability: {str(e)}")
			return 80.0  # Default
	
	def _get_simulated_features(self, work_order):
		"""Get simulated features (replace with actual data sources in production)"""
		# These would come from your manufacturing data in a real implementation
		import random
		
		return {
			'machine_availability_pct': round(random.uniform(70, 95), 2),
			'workstation': 'WS-' + random.choice(['A', 'B', 'C', 'D', 'E']),
			'shift_capacity_utilization_pct': round(random.uniform(60, 95), 2),
			'current_shift': random.choice(['Morning', 'Afternoon', 'Night']),
			'priority': work_order.get('priority') or 'Medium',
			'lead_time_hours': 24,
			'num_operations': random.randint(2, 8),
			'operator_experience_level': random.randint(3, 9),
			'historical_item_delay_rate_pct': round(random.uniform(10, 40), 2),
			'workstation_delay_rate_pct': round(random.uniform(5, 35), 2),
			'raw_material_stock_level_pct': round(random.uniform(50, 90), 2),
			'maintenance_scheduled': random.choice([0, 1]),
			'is_rush_order': 1 if work_order.get('priority') in ['High', 'Urgent'] else 0,
			'prev_order_time_deviation_pct': round(random.uniform(-10, 30), 2),
			'current_workload_count': random.randint(5, 15),
			'supplier_delay_risk_pct': round(random.uniform(5, 25), 2),
			'quality_issues_previous_batch': random.choice([0, 1]),
			'is_weekend_or_holiday': 0,
			'weather_risk_pct': round(random.uniform(0, 15), 2),
			'equipment_age_years': random.randint(2, 12),
			'inventory_turnover_rate': round(random.uniform(1.0, 4.0), 2),
			'supplier_dependencies_count': random.randint(3, 8)
		}
	
	def predict_delay(self, work_order_name):
		"""Main prediction function for a work order"""
		try:
			if not self.model_loaded:
				self.load_model()
			
			if not self.model_loaded:
				return {
					'error': 'Model not loaded',
					'delay_probability': 0,
					'risk_level': 'Unknown',
					'predicted_reason': 'Model unavailable'
				}
			
			# Get work order
			work_order = frappe.get_doc('Work Order', work_order_name)
			
			# Extract features
			features = self.extract_features_from_work_order(work_order)
			
			if not features:
				return {
					'error': 'Could not extract features',
					'delay_probability': 0,
					'risk_level': 'Unknown',
					'predicted_reason': 'Feature extraction failed'
				}
			
			# Make prediction
			prediction = self.predictor.predict(features)
			
			frappe.logger().info(f"Prediction completed for {work_order_name}: {prediction}")
			
			return prediction
			
		except Exception as e:
			frappe.logger().error(f"Prediction failed for {work_order_name}: {str(e)}")
			return {
				'error': str(e),
				'delay_probability': 0,
				'risk_level': 'Error',
				'predicted_reason': f'Prediction error: {str(e)}'
			}

# Global instance
prediction_service = PredictionService()