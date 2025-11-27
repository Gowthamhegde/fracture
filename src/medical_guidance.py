import json
from typing import Dict, List, Tuple
from dataclasses import dataclass
from pathlib import Path

@dataclass
class MedicalGuidance:
    """Medical guidance data structure"""
    fracture_type: str
    severity: str
    immediate_actions: List[str]
    medications: List[Dict[str, str]]
    treatment_plan: List[str]
    recovery_time: str
    warning_signs: List[str]
    when_to_seek_help: List[str]

class FractureGuidanceSystem:
    """Medical guidance system for fracture treatment"""
    
    def __init__(self):
        self.guidance_data = self._load_guidance_data()
    
    def _load_guidance_data(self) -> Dict:
        """Load medical guidance data"""
        return {
            "ankle_fracture": {
                "low": MedicalGuidance(
                    fracture_type="Ankle Fracture",
                    severity="Low",
                    immediate_actions=[
                        "Apply ice to reduce swelling (15-20 minutes every 2-3 hours)",
                        "Elevate the ankle above heart level when possible",
                        "Avoid weight-bearing activities",
                        "Use crutches or walking aids",
                        "Seek immediate medical attention for proper diagnosis"
                    ],
                    medications=[
                        {"name": "Ibuprofen", "dosage": "400-600mg every 6-8 hours", "purpose": "Pain relief and anti-inflammatory"},
                        {"name": "Acetaminophen", "dosage": "500-1000mg every 6-8 hours", "purpose": "Pain relief"},
                        {"name": "Topical pain relievers", "dosage": "Apply as directed", "purpose": "Local pain relief"}
                    ],
                    treatment_plan=[
                        "Rest and immobilization with cast or boot",
                        "Physical therapy after initial healing",
                        "Gradual return to weight-bearing activities",
                        "Range of motion exercises as prescribed"
                    ],
                    recovery_time="4-6 weeks",
                    warning_signs=[
                        "Increasing pain despite medication",
                        "Numbness or tingling in toes",
                        "Changes in skin color (blue/gray)",
                        "Increased swelling",
                        "Signs of infection (fever, drainage)"
                    ],
                    when_to_seek_help=[
                        "Severe pain that doesn't improve with rest and medication",
                        "Inability to bear weight",
                        "Visible deformity",
                        "Signs of infection",
                        "Loss of sensation or circulation"
                    ]
                ),
                "medium": MedicalGuidance(
                    fracture_type="Ankle Fracture",
                    severity="Medium",
                    immediate_actions=[
                        "Immobilize the ankle immediately",
                        "Apply ice packs to reduce swelling",
                        "Elevate the leg above heart level",
                        "Do not attempt to walk",
                        "Seek emergency medical care immediately"
                    ],
                    medications=[
                        {"name": "Morphine/Oxycodone", "dosage": "As prescribed by physician", "purpose": "Severe pain management"},
                        {"name": "Ibuprofen", "dosage": "600-800mg every 6-8 hours", "purpose": "Anti-inflammatory"},
                        {"name": "Muscle relaxants", "dosage": "As prescribed", "purpose": "Prevent muscle spasms"}
                    ],
                    treatment_plan=[
                        "Surgical intervention may be required",
                        "Cast or external fixation",
                        "Extended physical therapy",
                        "Gradual weight-bearing progression"
                    ],
                    recovery_time="6-12 weeks",
                    warning_signs=[
                        "Severe, uncontrolled pain",
                        "Complete loss of sensation",
                        "Compartment syndrome symptoms",
                        "Signs of blood clots"
                    ],
                    when_to_seek_help=[
                        "Immediate emergency care required",
                        "Any worsening of symptoms",
                        "Signs of complications"
                    ]
                )
            },
            "wrist_fracture": {
                "low": MedicalGuidance(
                    fracture_type="Wrist Fracture",
                    severity="Low",
                    immediate_actions=[
                        "Immobilize the wrist with a splint",
                        "Apply ice to reduce swelling",
                        "Elevate the hand above heart level",
                        "Avoid using the affected hand",
                        "Seek medical evaluation"
                    ],
                    medications=[
                        {"name": "Ibuprofen", "dosage": "400-600mg every 6-8 hours", "purpose": "Pain and inflammation"},
                        {"name": "Acetaminophen", "dosage": "500-1000mg every 6-8 hours", "purpose": "Pain relief"}
                    ],
                    treatment_plan=[
                        "Cast or splint immobilization",
                        "Hand therapy exercises",
                        "Gradual return to normal activities"
                    ],
                    recovery_time="4-6 weeks",
                    warning_signs=[
                        "Increasing pain",
                        "Swelling that worsens",
                        "Changes in finger color",
                        "Numbness or tingling"
                    ],
                    when_to_seek_help=[
                        "Severe pain",
                        "Visible deformity",
                        "Loss of finger movement",
                        "Signs of infection"
                    ]
                )
            },
            "arm_fracture": {
                "medium": MedicalGuidance(
                    fracture_type="Arm Fracture",
                    severity="Medium",
                    immediate_actions=[
                        "Immobilize the arm with a sling",
                        "Apply ice to reduce swelling",
                        "Support the arm to prevent movement",
                        "Seek immediate medical attention"
                    ],
                    medications=[
                        {"name": "Codeine", "dosage": "As prescribed", "purpose": "Pain management"},
                        {"name": "Ibuprofen", "dosage": "600-800mg every 6-8 hours", "purpose": "Anti-inflammatory"},
                        {"name": "Muscle relaxants", "dosage": "As prescribed", "purpose": "Prevent spasms"}
                    ],
                    treatment_plan=[
                        "Possible surgical repair",
                        "Cast or external fixation",
                        "Physical therapy",
                        "Gradual strength training"
                    ],
                    recovery_time="6-8 weeks",
                    warning_signs=[
                        "Severe increasing pain",
                        "Loss of circulation",
                        "Compartment syndrome",
                        "Infection signs"
                    ],
                    when_to_seek_help=[
                        "Immediate medical care needed",
                        "Any complications",
                        "Worsening symptoms"
                    ]
                )
            },
            "leg_fracture": {
                "high": MedicalGuidance(
                    fracture_type="Leg Fracture",
                    severity="High",
                    immediate_actions=[
                        "Do not move the patient",
                        "Immobilize the leg completely",
                        "Call emergency services immediately",
                        "Monitor for shock",
                        "Apply pressure to any bleeding"
                    ],
                    medications=[
                        {"name": "Morphine", "dosage": "Hospital administration only", "purpose": "Severe pain management"},
                        {"name": "Antibiotics", "dosage": "As prescribed", "purpose": "Prevent infection"},
                        {"name": "Blood thinners", "dosage": "As prescribed", "purpose": "Prevent clots"}
                    ],
                    treatment_plan=[
                        "Emergency surgical intervention",
                        "Internal fixation with plates/rods",
                        "Extended hospitalization",
                        "Long-term physical therapy"
                    ],
                    recovery_time="3-6 months",
                    warning_signs=[
                        "Signs of shock",
                        "Severe bleeding",
                        "Loss of pulse below fracture",
                        "Compartment syndrome"
                    ],
                    when_to_seek_help=[
                        "Emergency medical care required immediately",
                        "Any life-threatening complications"
                    ]
                )
            },
            "rib_fracture": {
                "high": MedicalGuidance(
                    fracture_type="Rib Fracture",
                    severity="High",
                    immediate_actions=[
                        "Avoid deep breathing exercises initially",
                        "Do not bind or wrap the chest",
                        "Seek immediate medical attention",
                        "Monitor breathing difficulty",
                        "Position patient comfortably"
                    ],
                    medications=[
                        {"name": "Oxycodone", "dosage": "As prescribed", "purpose": "Pain management"},
                        {"name": "Ibuprofen", "dosage": "600-800mg every 6-8 hours", "purpose": "Anti-inflammatory"},
                        {"name": "Cough suppressants", "dosage": "As needed", "purpose": "Prevent painful coughing"}
                    ],
                    treatment_plan=[
                        "Pain management priority",
                        "Breathing exercises (gradual)",
                        "Monitor for complications",
                        "Gradual activity increase"
                    ],
                    recovery_time="6-8 weeks",
                    warning_signs=[
                        "Difficulty breathing",
                        "Chest pain with breathing",
                        "Coughing up blood",
                        "Signs of pneumonia"
                    ],
                    when_to_seek_help=[
                        "Breathing difficulties",
                        "Severe chest pain",
                        "Signs of internal bleeding",
                        "Pneumothorax symptoms"
                    ]
                )
            }
        }
    
    def get_guidance(self, fracture_type: str, severity: str) -> MedicalGuidance:
        """Get medical guidance for specific fracture type and severity"""
        fracture_type = fracture_type.lower().replace(" ", "_")
        severity = severity.lower()
        
        if fracture_type in self.guidance_data:
            if severity in self.guidance_data[fracture_type]:
                return self.guidance_data[fracture_type][severity]
            else:
                # Default to medium severity if specific not found
                available_severities = list(self.guidance_data[fracture_type].keys())
                default_severity = available_severities[0]
                return self.guidance_data[fracture_type][default_severity]
        
        # Return generic guidance if fracture type not found
        return self._get_generic_guidance(severity)
    
    def _get_generic_guidance(self, severity: str) -> MedicalGuidance:
        """Provide generic fracture guidance"""
        return MedicalGuidance(
            fracture_type="General Fracture",
            severity=severity.capitalize(),
            immediate_actions=[
                "Immobilize the affected area",
                "Apply ice to reduce swelling",
                "Elevate if possible",
                "Seek medical attention",
                "Do not move unnecessarily"
            ],
            medications=[
                {"name": "Ibuprofen", "dosage": "400-600mg every 6-8 hours", "purpose": "Pain and inflammation"},
                {"name": "Acetaminophen", "dosage": "500-1000mg every 6-8 hours", "purpose": "Pain relief"}
            ],
            treatment_plan=[
                "Medical evaluation required",
                "Immobilization as prescribed",
                "Follow-up appointments",
                "Physical therapy if needed"
            ],
            recovery_time="4-8 weeks (varies)",
            warning_signs=[
                "Increasing pain",
                "Swelling that worsens",
                "Changes in circulation",
                "Signs of infection"
            ],
            when_to_seek_help=[
                "Severe pain",
                "Visible deformity",
                "Loss of function",
                "Any concerning symptoms"
            ]
        )
    
    def get_emergency_contacts(self) -> Dict[str, str]:
        """Get emergency contact information"""
        return {
            "Emergency Services": "911",
            "Poison Control": "1-800-222-1222",
            "National Suicide Prevention Lifeline": "988",
            "Crisis Text Line": "Text HOME to 741741"
        }
    
    def get_disclaimer(self) -> str:
        """Get medical disclaimer"""
        return """
        ⚠️ IMPORTANT MEDICAL DISCLAIMER:
        
        This information is for educational purposes only and should not replace professional medical advice, diagnosis, or treatment. 
        
        - Always consult with a qualified healthcare provider for proper diagnosis and treatment
        - In case of emergency, call 911 immediately
        - Do not delay seeking professional medical care based on this information
        - Individual cases may vary significantly from general guidelines
        - Medication dosages should only be taken as prescribed by a licensed physician
        
        This AI system is not a substitute for professional medical judgment.
        """

def main():
    """Test the medical guidance system"""
    guidance_system = FractureGuidanceSystem()
    
    # Test different fracture types
    test_cases = [
        ("ankle_fracture", "low"),
        ("wrist_fracture", "low"),
        ("leg_fracture", "high"),
        ("rib_fracture", "high")
    ]
    
    for fracture_type, severity in test_cases:
        print(f"\n=== {fracture_type.upper()} - {severity.upper()} SEVERITY ===")
        guidance = guidance_system.get_guidance(fracture_type, severity)
        
        print(f"Fracture Type: {guidance.fracture_type}")
        print(f"Severity: {guidance.severity}")
        print(f"Recovery Time: {guidance.recovery_time}")
        print(f"Immediate Actions: {guidance.immediate_actions[:2]}...")
        print(f"Medications: {len(guidance.medications)} prescribed")
        print(f"Warning Signs: {len(guidance.warning_signs)} to monitor")

if __name__ == "__main__":
    main()
