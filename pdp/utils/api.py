import frappe
from frappe import _
from .prediction_service import prediction_service

@frappe.whitelist()
def predict_work_order_delay(work_order_name):
	"""API endpoint to predict delay for a work order"""
	try:
		if not work_order_name:
			frappe.throw(_("Work Order name is required"))
		
		# Check if work order exists
		if not frappe.db.exists('Work Order', work_order_name):
			frappe.throw(_("Work Order not found"))
		
		# Make prediction
		result = prediction_service.predict_delay(work_order_name)
		
		# Update work order with prediction results
		work_order = frappe.get_doc('Work Order', work_order_name)
		work_order.custom_ai_delay = result.get('delay_probability', 0)
		work_order.custom_reason = result.get('predicted_reason', '')
		work_order.custom_last_updated = frappe.utils.now()
		work_order.custom_risk_level = result.get('risk_level', 'Normal')
		work_order.save()
		
		frappe.db.commit()
		
		return {
			'success': True,
			'result': result,
			'message': _('Prediction completed successfully')
		}
		
	except Exception as e:
		frappe.logger().error(f"API prediction error: {str(e)}")
		frappe.db.rollback()
		return {
			'success': False,
			'error': str(e),
			'message': _('Prediction failed')
		}

@frappe.whitelist()
def batch_predict_delays():
	"""Predict delays for all draft work orders"""
	try:
		# Get all draft work orders
		draft_work_orders = frappe.get_all('Work Order',
			filters={'status': 'Draft'},
			fields=['name']
		)
		
		results = []
		for wo in draft_work_orders:
			result = predict_work_order_delay(wo.name)
			results.append({
				'work_order': wo.name,
				'result': result
			})
		
		return {
			'success': True,
			'processed': len(results),
			'results': results
		}
		
	except Exception as e:
		frappe.logger().error(f"Batch prediction error: {str(e)}")
		return {
			'success': False,
			'error': str(e)
		}