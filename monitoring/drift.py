"""monitoring/drift.py — مراقبة انحراف البيانات (Data Drift) وتحديد متى نعيد التدريب.

الفكرة: نقارن توزيع البيانات الجديدة مع بيانات التدريب، وإذا تغيّر التوزيع
بشكل كبير نطلق إعادة تدريب النموذج.

⏳ سيتم تنفيذها في المحاضرات القادمة.
"""


def drift_report(reference, current) -> dict:
    """تقارن بين بيانات التدريب (reference) والبيانات الجديدة (current)."""
    raise NotImplementedError("سيتم تنفيذها في محاضرة قادمة")


def should_retrain(report: dict) -> bool:
    """ترجع True إذا كان الانحراف كبيراً ويستدعي إعادة التدريب."""
    raise NotImplementedError("سيتم تنفيذها في محاضرة قادمة")
