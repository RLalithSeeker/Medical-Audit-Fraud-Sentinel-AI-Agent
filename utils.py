"""
Vaidya-RAD: NLP Translators & Utility Handlers
===============================================
Assistive functions for PPD/CPD Reviewers.
Translates arrays of diagnostic probabilities into plain, human-readable English.
"""
from config import PATHOLOGIES

# Plain language mappings for PPD/CPD rapid review
CLINICAL_TO_PLAIN_ENGLISH = {
    'Atelectasis': 'partial lung collapse (Atelectasis)',
    'Cardiomegaly': 'an enlarged heart shadow (Cardiomegaly)',
    'Effusion': 'fluid accumulation in the lungs (Pleural Effusion)',
    'Infiltration': 'substance in the lung tissue, such as fluid or pus (Infiltration)',
    'Mass': 'a tissue mass or lesion (Mass)',
    'Nodule': 'a small nodule or growth (Nodule)',
    'Pneumonia': 'lung infection (Pneumonia)',
    'Pneumothorax': 'air trapped in the chest cavity (Pneumothorax)',
    'Consolidation': 'solidified lung tissue (Consolidation)',
    'Edema': 'excess fluid swelling (Edema)',
    'Emphysema': 'damaged air sacs (Emphysema)',
    'Fibrosis': 'scarring of lung tissue (Fibrosis)',
    'Pleural_Thickening': 'thickening of the lung lining (Pleural Thickening)',
    'Hernia': 'a displaced organ (Hernia)'
}

class PlainLanguageTranslator:
    @staticmethod
    def translate_findings(probs, optimal_thresholds, sensitivity_fallback=0.15):
        """
        Converts array of logits/probs into a plain language summary.
        Example outcome: "The AI analysis indicates possible fluid accumulation in the lungs (Pleural Effusion) and an enlarged heart shadow (Cardiomegaly)."
        """
        detected = []
        for i, path in enumerate(PATHOLOGIES):
            thresh = optimal_thresholds.get(path, sensitivity_fallback)
            if probs[i] > thresh:
                detected.append(CLINICAL_TO_PLAIN_ENGLISH.get(path, path))
        
        if len(detected) == 0:
            return "The AI analysis indicates the lungs and cardiac silhouette appear clear with no significant pathological findings.", []
            
        if len(detected) == 1:
            summary = f"The AI analysis indicates possible {detected[0]}."
        elif len(detected) == 2:
            summary = f"The AI analysis indicates possible {detected[0]} and {detected[1]}."
        else:
            joined = ", ".join(detected[:-1]) + f", and {detected[-1]}"
            summary = f"The AI analysis indicates possible {joined}."
            
        return summary, detected
