"""
Machine Learning Model for Production Delay Prediction
Trains multiple classifiers and provides prediction capabilities
"""

import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
							f1_score, classification_report, confusion_matrix, 
							roc_auc_score, roc_curve)
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class ProductionDelayPredictor:
	def __init__(self):
		self.models = {}
		self.best_model = None
		self.best_model_name = None
		self.scaler = StandardScaler()
		self.label_encoders = {}
		self.feature_importance = None
		self.feature_names = None
		
	def load_data(self, filepath='/home/greyhatbeast/my-benches/trials/apps/pdp/pdp/utils/training_data.csv'):
		"""Load and prepare dataset"""
		print(f"Loading data from {filepath}...")
		self.df = pd.read_csv(filepath)
		print(f"Loaded {len(self.df)} records")
		return self.df
	
	def preprocess_data(self, df=None):
		"""Preprocess data for training"""
		if df is None:
			df = self.df.copy()
		else:
			df = df.copy()
		
		# Separate features and target
		if 'is_delayed' in df.columns:
			y = df['is_delayed']
			X = df.drop(['is_delayed', 'work_order_id', 'planned_start_date', 
						'delay_probability_score'], axis=1, errors='ignore')
		else:
			y = None
			X = df.drop(['work_order_id', 'planned_start_date'], axis=1, errors='ignore')
		
		# Encode categorical variables
		categorical_cols = X.select_dtypes(include=['object']).columns
		
		for col in categorical_cols:
			if col not in self.label_encoders:
				self.label_encoders[col] = LabelEncoder()
				X[col] = self.label_encoders[col].fit_transform(X[col])
			else:
				# Handle unknown categories during prediction
				X[col] = X[col].map(lambda x: x if x in self.label_encoders[col].classes_ 
									else self.label_encoders[col].classes_[0])
				X[col] = self.label_encoders[col].transform(X[col])
		
		# Store feature names
		self.feature_names = X.columns.tolist()
		
		return X, y
	
	def train_models(self, test_size=0.2, random_state=42):
		"""Train multiple ML models"""
		print("\nPreprocessing data...")
		X, y = self.preprocess_data()
		
		# Split data
		X_train, X_test, y_train, y_test = train_test_split(
			X, y, test_size=test_size, random_state=random_state, stratify=y
		)
		
		# Scale features
		print("Scaling features...")
		X_train_scaled = self.scaler.fit_transform(X_train)
		X_test_scaled = self.scaler.transform(X_test)
		
		# Store test data for evaluation
		self.X_test = X_test_scaled
		self.y_test = y_test
		
		# Define models
		models_to_train = {
			'Logistic Regression': LogisticRegression(random_state=random_state, max_iter=1000),
			'Decision Tree': DecisionTreeClassifier(random_state=random_state, max_depth=10),
			'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=10),
			'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=random_state, max_depth=5)
		}
		
		# Train and evaluate each model
		results = {}
		print("\nTraining models...")
		print("="*70)
		
		for name, model in models_to_train.items():
			print(f"\nTraining {name}...")
			
			# Train
			model.fit(X_train_scaled, y_train)
			
			# Predictions
			y_pred = model.predict(X_test_scaled)
			y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
			
			# Metrics
			accuracy = accuracy_score(y_test, y_pred)
			precision = precision_score(y_test, y_pred)
			recall = recall_score(y_test, y_pred)
			f1 = f1_score(y_test, y_pred)
			roc_auc = roc_auc_score(y_test, y_pred_proba)
			
			# Cross-validation score
			cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
			cv_mean = cv_scores.mean()
			
			results[name] = {
				'accuracy': accuracy,
				'precision': precision,
				'recall': recall,
				'f1_score': f1,
				'roc_auc': roc_auc,
				'cv_score': cv_mean,
				'model': model
			}
			
			# Store model
			self.models[name] = model
			
			# Print results
			print(f"  Accuracy:  {accuracy:.4f}")
			print(f"  Precision: {precision:.4f}")
			print(f"  Recall:    {recall:.4f}")
			print(f"  F1-Score:  {f1:.4f}")
			print(f"  ROC-AUC:   {roc_auc:.4f}")
			print(f"  CV Score:  {cv_mean:.4f}")
		
		# Select best model based on F1 score
		print("\n" + "="*70)
		best_model_name = max(results, key=lambda x: results[x]['f1_score'])
		self.best_model = self.models[best_model_name]
		self.best_model_name = best_model_name
		
		print(f"\nBest Model: {best_model_name}")
		print(f"F1-Score: {results[best_model_name]['f1_score']:.4f}")
		
		# Feature importance for tree-based models
		if hasattr(self.best_model, 'feature_importances_'):
			self.feature_importance = pd.DataFrame({
				'feature': self.feature_names,
				'importance': self.best_model.feature_importances_
			}).sort_values('importance', ascending=False)
			
			print("\nTop 10 Important Features:")
			print(self.feature_importance.head(10))
		
		return results
	
	def predict(self, work_order_data):
		"""
		Predict delay for a new work order
		
		Parameters:
		-----------
		work_order_data : dict or DataFrame
			Work order features
			
		Returns:
		--------
		dict : Prediction results with probability and reason
		"""
		if self.best_model is None:
			raise ValueError("Model not trained yet. Call train_models() first.")
		
		# Convert dict to DataFrame if needed
		if isinstance(work_order_data, dict):
			df_input = pd.DataFrame([work_order_data])
		else:
			df_input = work_order_data.copy()
		
		# Preprocess
		X, _ = self.preprocess_data(df_input)
		X_scaled = self.scaler.transform(X)
		
		# Predict
		prediction = self.best_model.predict(X_scaled)[0]
		probability = self.best_model.predict_proba(X_scaled)[0]
		
		# Generate reason
		reason = self._generate_delay_reason(df_input.iloc[0], probability[1])
		
		# Determine risk level
		prob_pct = probability[1] * 100
		if prob_pct < 30:
			risk_level = "Low"
		elif prob_pct < 60:
			risk_level = "Normal"
		else:
			risk_level = "High"
		
		result = {
			'is_delayed': bool(prediction),
			'delay_probability': round(probability[1] * 100, 2),
			'on_time_probability': round(probability[0] * 100, 2),
			'risk_level': risk_level,
			'predicted_reason': reason,
			'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
			'model_used': self.best_model_name
		}
		
		return result
	
	def _generate_delay_reason(self, work_order, delay_prob):
		"""Generate human-readable reason for delay prediction"""
		reasons = []
		
		# Check material availability
		if work_order.get('material_availability_pct', 100) < 80:
			reasons.append(f"Material availability is low ({work_order['material_availability_pct']:.1f}%)")
		
		# Check machine availability
		if work_order.get('machine_availability_pct', 100) < 75:
			reasons.append(f"Machine availability is low ({work_order['machine_availability_pct']:.1f}%)")
		
		# Check shift capacity
		if work_order.get('shift_capacity_utilization_pct', 0) > 85:
			reasons.append(f"Shift capacity highly utilized ({work_order['shift_capacity_utilization_pct']:.1f}%)")
		
		# Check raw material stock
		if work_order.get('raw_material_stock_level_pct', 100) < 70:
			reasons.append(f"Raw material stock is low ({work_order['raw_material_stock_level_pct']:.1f}%)")
		
		# Check maintenance
		if work_order.get('maintenance_scheduled', 0) == 1:
			reasons.append("Maintenance is scheduled during production period")
		
		# Check workload
		if work_order.get('current_workload_count', 0) > 10:
			reasons.append(f"High current workload ({work_order['current_workload_count']} active orders)")
		
		# Check operator experience
		if work_order.get('operator_experience_level', 10) < 5:
			reasons.append(f"Operator experience is limited (level {work_order['operator_experience_level']}/10)")
		
		# Check historical delays
		if work_order.get('historical_item_delay_rate_pct', 0) > 30:
			reasons.append(f"Item has high historical delay rate ({work_order['historical_item_delay_rate_pct']:.1f}%)")
		
		# Check supplier risk
		if work_order.get('supplier_delay_risk_pct', 0) > 25:
			reasons.append(f"High supplier delay risk ({work_order['supplier_delay_risk_pct']:.1f}%)")
		
		# Check quality issues
		if work_order.get('quality_issues_previous_batch', 0) == 1:
			reasons.append("Quality issues detected in previous batch")
		
		# Check BOM complexity
		if work_order.get('bom_complexity', 0) > 15:
			reasons.append(f"High BOM complexity ({work_order['bom_complexity']} components)")
		
		# Check equipment age
		if work_order.get('equipment_age_years', 0) > 10:
			reasons.append(f"Aging equipment ({work_order['equipment_age_years']} years old)")
		
		if not reasons:
			if delay_prob > 0.5:
				reasons.append("Multiple minor factors contributing to delay risk")
			else:
				reasons.append("All factors are favorable for on-time completion")
		
		return " | ".join(reasons[:3])  # Return top 3 reasons
	
	def save_model(self, filepath='production_delay_model.pkl'):
		"""Save trained model and preprocessing objects"""
		if self.best_model is None:
			raise ValueError("No model to save. Train a model first.")
		
		model_package = {
			'model': self.best_model,
			'model_name': self.best_model_name,
			'scaler': self.scaler,
			'label_encoders': self.label_encoders,
			'feature_names': self.feature_names,
			'feature_importance': self.feature_importance
		}
		
		with open(filepath, 'wb') as f:
			pickle.dump(model_package, f)
		
		print(f"\nModel saved to {filepath}")
	
	def load_model(self, filepath='production_delay_model.pkl'):
		"""Load trained model"""
		with open(filepath, 'rb') as f:
			model_package = pickle.load(f)
		
		self.best_model = model_package['model']
		self.best_model_name = model_package['model_name']
		self.scaler = model_package['scaler']
		self.label_encoders = model_package['label_encoders']
		self.feature_names = model_package['feature_names']
		self.feature_importance = model_package.get('feature_importance')
		
		print(f"Model loaded: {self.best_model_name}")
	
	def generate_classification_report(self):
		"""Generate detailed classification report"""
		if self.best_model is None or self.X_test is None:
			raise ValueError("Model not trained yet.")
		
		y_pred = self.best_model.predict(self.X_test)
		
		print("\nDetailed Classification Report:")
		print("="*70)
		print(classification_report(self.y_test, y_pred, 
								   target_names=['On-Time', 'Delayed']))
		
		print("\nConfusion Matrix:")
		cm = confusion_matrix(self.y_test, y_pred)
		print(f"                 Predicted")
		print(f"                On-Time  Delayed")
		print(f"Actual On-Time    {cm[0][0]:4d}     {cm[0][1]:4d}")
		print(f"       Delayed    {cm[1][0]:4d}     {cm[1][1]:4d}")


# Main execution
if __name__ == "__main__":
	# Initialize predictor
	predictor = ProductionDelayPredictor()
	
	# Load data
	predictor.load_data('/home/greyhatbeast/my-benches/trials/apps/pdp/pdp/utils/training_data.csv')
	
	# Train models
	results = predictor.train_models()
	
	# Generate detailed report
	predictor.generate_classification_report()
	
	# Save model
	predictor.save_model('production_delay_model.pkl')
	
	# Test prediction with sample data
	print("\n" + "="*70)
	print("Testing prediction with sample work order:")
	print("="*70)
	
	sample_work_order = {
		'item_code': 'ITEM-001',
		'qty_to_manufacture': 100,
		'material_availability_pct': 65.0,
		'machine_availability_pct': 70.0,
		'workstation': 'WS-A',
		'shift_capacity_utilization_pct': 90.0,
		'current_shift': 'Morning',
		'priority': 'High',
		'lead_time_hours': 24,
		'num_operations': 5,
		'operator_experience_level': 4,
		'bom_complexity': 12,
		'historical_item_delay_rate_pct': 35.0,
		'workstation_delay_rate_pct': 25.0,
		'raw_material_stock_level_pct': 60.0,
		'maintenance_scheduled': 1,
		'is_rush_order': 1,
		'prev_order_time_deviation_pct': 20.0,
		'current_workload_count': 12,
		'supplier_delay_risk_pct': 30.0,
		'quality_issues_previous_batch': 0,
		'is_weekend_or_holiday': 0,
		'weather_risk_pct': 10.0,
		'equipment_age_years': 8,
		'inventory_turnover_rate': 2.5,
		'supplier_dependencies_count': 5
	}
	
	prediction = predictor.predict(sample_work_order)
	
	print("\nPrediction Result:")
	print(f"  Delay Probability: {prediction['delay_probability']:.2f}%")
	print(f"  Risk Level: {prediction['risk_level']}")
	print(f"  Predicted Status: {'DELAYED' if prediction['is_delayed'] else 'ON-TIME'}")
	print(f"  Reason: {prediction['predicted_reason']}")
	print(f"  Model Used: {prediction['model_used']}")
	
	print("\n" + "="*70)
	print("Training complete! Model ready for integration with ERPNext.")
	print("="*70)