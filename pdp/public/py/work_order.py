import frappe
from frappe.model.document import Document

class CustomWorkOrder(Document):
	def validate(self):
		"""Auto-predict when work order is saved and in Draft status"""
		if self.is_new() and self.status == "Draft":
			self.trigger_delay_prediction()

	def trigger_delay_prediction(self):
		"""Trigger delay prediction for this work order"""
		try:
			from pdp.utils.api import predict_work_order_delay
			result = predict_work_order_delay(self.name)
			if result.get('success'):
				frappe.msgprint(
					msg=f"AI Prediction: {result['result']['delay_probability']:.1f}% delay probability ({result['result']['risk_level']} risk)",
					title="AI Delay Prediction",
					indicator="green" if result['result']['risk_level'] == "Low" else "orange" if result['result']['risk_level'] == "Normal" else "red"
				)
		except Exception as e:
			frappe.log_error(f"Auto-delay prediction failed: {str(e)}")
			# Don't show error to user for auto-prediction

	@frappe.whitelist()
	def predict_delay(self):
		"""Manual prediction trigger - called from JavaScript"""
		try:
			from pdp.utils.api import predict_work_order_delay
			result = predict_work_order_delay(self.name)
			
			if result.get('success'):
				prediction = result['result']
				
				# Update fields
				self.custom_ai_delay = prediction['delay_probability']
				self.custom_risk_level = prediction['risk_level']
				self.custom_predicted_reason = prediction['predicted_reason']
				self.custom_is_delayed = prediction['is_delayed']
				
				# Show success message
				frappe.msgprint(
					msg=f"""
					AI Delay Prediction Completed:<br>
					• Delay Probability: <b>{prediction['delay_probability']:.1f}%</b><br>
					• Risk Level: <b>{prediction['risk_level']}</b><br>
					• Status: <b>{'DELAYED' if prediction['is_delayed'] else 'ON-TIME'}</b><br>
					• Reason: {prediction['predicted_reason']}
					""",
					title="AI Prediction Result",
					indicator="green" if prediction['risk_level'] == "Low" else "orange" if prediction['risk_level'] == "Normal" else "red",
					as_table=True
				)
				
				return result
			else:
				frappe.msgprint(
					msg=f"Prediction failed: {result.get('message', 'Unknown error')}",
					title="Prediction Error",
					indicator="red"
				)
				return result
				
		except Exception as e:
			frappe.msgprint(
				msg=f"Prediction error: {str(e)}",
				title="Prediction Failed",
				indicator="red"
			)
			frappe.log_error(f"Delay prediction failed for {self.name}: {str(e)}")
			return {'success': False, 'error': str(e)}