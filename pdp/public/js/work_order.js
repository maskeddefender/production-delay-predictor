frappe.ui.form.on('Work Order', {
	refresh: function(frm) {
		// Add Predict Delay button to the form
		if (frm.doc.docstatus === 0) { // Only for Draft documents
			frm.add_custom_button(__('Predict AI Delay'), function() {
				frm.call({
					method: 'predict_delay',
					doc: frm.doc,
					freeze: true,
					freeze_message: __('Calculating delay probability...')
				}).then(r => {
					if (r.message) {
						frm.reload_doc();
					}
				});
			}).addClass('btn-primary');
		}

		// Apply color coding to risk level field
		applyRiskLevelStyling(frm);
	},

	custom_risk_level: function(frm) {
		// Update styling when risk level changes
		applyRiskLevelStyling(frm);
	},

	custom_ai_delay: function(frm) {
		// Update risk level based on probability
		updateRiskLevelFromProbability(frm);
	}
});

function applyRiskLevelStyling(frm) {
	if (frm.doc.custom_risk_level && frm.fields_dict['custom_risk_level']) {
		const riskField = frm.fields_dict['custom_risk_level'].$wrapper;
		const riskLevel = frm.doc.custom_risk_level.toLowerCase();
		
		// Remove all risk classes first
		riskField.removeClass('risk-low risk-normal risk-high risk-unknown');
		
		// Add appropriate risk class
		riskField.addClass('risk-' + riskLevel);
		
		// Also style the AI Delay Prediction tab
		const aiTab = $('[data-fieldname="custom_ai_delay_prediction"]');
		if (aiTab.length) {
			aiTab.removeClass('tab-low tab-normal tab-high');
			aiTab.addClass('tab-' + riskLevel);
		}
	}
}

function updateRiskLevelFromProbability(frm) {
	if (frm.doc.custom_ai_delay !== undefined && !frm.doc.custom_risk_level) {
		let riskLevel = "Normal";
		if (frm.doc.custom_ai_delay < 30) {
			riskLevel = "Low";
		} else if (frm.doc.custom_ai_delay >= 60) {
			riskLevel = "High";
		}
		
		// Only set if not already set
		frm.set_value('custom_risk_level', riskLevel);
	}
}