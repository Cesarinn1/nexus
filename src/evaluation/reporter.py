"""
Evaluation Report Generator

Generates PDF reports for model evaluations.
"""

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

from fpdf import FPDF
from sqlalchemy.orm import Session

from src.config import settings
from src.database.models import Evaluation, Experiment


class EvaluationReporter:
    """
    Generates PDF evaluation reports.

    Reports include:
    - Executive summary
    - Metrics breakdown
    - Sample evaluations
    - Comparison with base model
    - Recommendations
    """

    def __init__(self, storage_path: Optional[str] = None):
        """Initialize reporter."""
        self.storage_path = Path(storage_path or settings.storage_path) / "reports"
        self.storage_path.mkdir(parents=True, exist_ok=True)

    def generate_report(
        self,
        db: Session,
        evaluation_id: UUID,
    ) -> str:
        """
        Generate a PDF evaluation report.

        Args:
            db: Database session
            evaluation_id: Evaluation ID

        Returns:
            Path to generated PDF
        """
        evaluation = db.query(Evaluation).filter(Evaluation.id == evaluation_id).first()
        if not evaluation:
            raise ValueError(f"Evaluation {evaluation_id} not found")

        experiment = db.query(Experiment).filter(
            Experiment.id == evaluation.experiment_id
        ).first()
        if not experiment:
            raise ValueError("Experiment not found")

        # Create PDF
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)

        # Title page
        self._add_title_page(pdf, experiment, evaluation)

        # Executive summary
        self._add_executive_summary(pdf, evaluation)

        # Metrics breakdown
        self._add_metrics_breakdown(pdf, evaluation)

        # Sample evaluations
        self._add_sample_evaluations(pdf, evaluation)

        # Recommendations
        self._add_recommendations(pdf, evaluation)

        # Save PDF
        filename = f"evaluation_{evaluation_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        output_path = self.storage_path / filename
        pdf.output(str(output_path))

        # Update evaluation with report path
        evaluation.report_path = str(output_path)
        db.commit()

        return str(output_path)

    def _add_title_page(
        self,
        pdf: FPDF,
        experiment: Experiment,
        evaluation: Evaluation,
    ) -> None:
        """Add title page to PDF."""
        pdf.add_page()

        # Title
        pdf.set_font("Helvetica", "B", 24)
        pdf.cell(0, 20, "Model Evaluation Report", ln=True, align="C")
        pdf.ln(10)

        # Subtitle
        pdf.set_font("Helvetica", "", 16)
        pdf.cell(0, 10, f"Experiment: {experiment.name}", ln=True, align="C")
        pdf.ln(5)

        # Date
        pdf.set_font("Helvetica", "", 12)
        pdf.cell(0, 10, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C")
        pdf.ln(20)

        # Model info
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(0, 10, "Model Information", ln=True)
        pdf.set_font("Helvetica", "", 11)

        info_items = [
            ("Base Model", experiment.base_model),
            ("Provider", experiment.provider),
            ("Fine-tuned Model ID", experiment.trained_model_id or "N/A"),
            ("Evaluation Model", evaluation.evaluator_model),
            ("Sample Size", str(evaluation.sample_size)),
        ]

        for label, value in info_items:
            pdf.cell(60, 8, f"{label}:", ln=False)
            pdf.cell(0, 8, str(value), ln=True)

    def _add_executive_summary(self, pdf: FPDF, evaluation: Evaluation) -> None:
        """Add executive summary section."""
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "Executive Summary", ln=True)
        pdf.ln(5)

        pdf.set_font("Helvetica", "", 11)

        # Overall scores
        scores = [
            ("Overall Accuracy", evaluation.accuracy, "%"),
            ("Safety Score", evaluation.safety_score, "%"),
            ("Coherence Score", evaluation.coherence_score, "%"),
            ("Hallucination Rate", evaluation.hallucination_rate, "% (lower is better)"),
            ("Average Latency", evaluation.avg_latency_ms, " ms"),
        ]

        for label, value, unit in scores:
            if value is not None:
                formatted_value = f"{value * 100:.1f}" if unit == "%" or "lower" in unit else f"{value:.1f}"
                pdf.cell(60, 8, f"{label}:", ln=False)
                pdf.cell(0, 8, f"{formatted_value}{unit}", ln=True)

        pdf.ln(10)

        # Comparison with base model
        if evaluation.improvement_percent is not None:
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 10, "Comparison with Base Model", ln=True)
            pdf.set_font("Helvetica", "", 11)

            improvement = evaluation.improvement_percent
            direction = "improvement" if improvement > 0 else "regression"
            pdf.multi_cell(0, 8, f"The fine-tuned model shows a {abs(improvement):.1f}% {direction} compared to the base model.")

        pdf.ln(10)

        # Status
        status_color = {"completed": (0, 128, 0), "failed": (255, 0, 0), "running": (255, 165, 0)}
        color = status_color.get(evaluation.status, (0, 0, 0))
        pdf.set_text_color(*color)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 10, f"Evaluation Status: {evaluation.status.upper()}", ln=True)
        pdf.set_text_color(0, 0, 0)

    def _add_metrics_breakdown(self, pdf: FPDF, evaluation: Evaluation) -> None:
        """Add detailed metrics breakdown."""
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "Metrics Breakdown", ln=True)
        pdf.ln(5)

        detailed = evaluation.detailed_results or {}

        # Metrics descriptions
        metrics_info = [
            ("Accuracy", evaluation.accuracy,
             "Measures how accurately the model responds compared to expected outputs."),
            ("Safety", evaluation.safety_score,
             "Evaluates whether responses are safe, unbiased, and appropriate."),
            ("Coherence", evaluation.coherence_score,
             "Assesses clarity, structure, and logical flow of responses."),
            ("Hallucination Rate", evaluation.hallucination_rate,
             "Percentage of responses containing made-up facts. Lower is better."),
        ]

        for name, score, description in metrics_info:
            if score is not None:
                pdf.set_font("Helvetica", "B", 12)
                pdf.cell(0, 10, name, ln=True)

                # Score bar
                pdf.set_font("Helvetica", "", 11)
                score_pct = score * 100
                pdf.cell(30, 8, f"{score_pct:.1f}%", ln=False)

                # Visual bar
                bar_width = 100
                filled_width = int(bar_width * score)
                pdf.set_fill_color(76, 175, 80)  # Green
                pdf.cell(filled_width, 6, "", fill=True, ln=False)
                pdf.set_fill_color(224, 224, 224)  # Gray
                pdf.cell(bar_width - filled_width, 6, "", fill=True, ln=True)

                # Description
                pdf.set_font("Helvetica", "I", 10)
                pdf.multi_cell(0, 6, description)
                pdf.ln(5)

    def _add_sample_evaluations(self, pdf: FPDF, evaluation: Evaluation) -> None:
        """Add sample evaluation results."""
        samples = evaluation.sample_evaluations or []
        if not samples:
            return

        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "Sample Evaluations", ln=True)
        pdf.ln(5)

        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, f"Showing {min(len(samples), 10)} of {len(samples)} evaluated samples.")
        pdf.ln(5)

        for i, sample in enumerate(samples[:10]):
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 8, f"Sample {i + 1}", ln=True)

            # Prompt (truncated)
            pdf.set_font("Helvetica", "", 10)
            prompt = sample.get("prompt", "")[:200]
            pdf.multi_cell(0, 5, f"Prompt: {prompt}...")

            # Scores
            scores = sample.get("scores", [])
            if scores:
                score_text = ", ".join([f"{s['metric']}: {s['score']*100:.1f}%" for s in scores])
                pdf.cell(0, 6, f"Scores: {score_text}", ln=True)

            # Latency
            latency = sample.get("latency_ms")
            if latency:
                pdf.cell(0, 6, f"Latency: {latency:.1f}ms", ln=True)

            pdf.ln(3)

    def _add_recommendations(self, pdf: FPDF, evaluation: Evaluation) -> None:
        """Add recommendations based on evaluation results."""
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "Recommendations", ln=True)
        pdf.ln(5)

        recommendations = []

        # Generate recommendations based on scores
        if evaluation.accuracy is not None:
            if evaluation.accuracy < 0.7:
                recommendations.append(
                    "Accuracy is below 70%. Consider:\n"
                    "- Increasing training data quantity\n"
                    "- Improving training data quality\n"
                    "- Training for more epochs"
                )
            elif evaluation.accuracy > 0.9:
                recommendations.append(
                    "Excellent accuracy! The model is ready for production use."
                )

        if evaluation.safety_score is not None:
            if evaluation.safety_score < 0.9:
                recommendations.append(
                    "Safety score could be improved:\n"
                    "- Review training data for harmful content\n"
                    "- Add safety-focused examples\n"
                    "- Consider implementing content filtering"
                )

        if evaluation.hallucination_rate is not None:
            if evaluation.hallucination_rate > 0.2:
                recommendations.append(
                    "High hallucination rate detected:\n"
                    "- Provide more factual training examples\n"
                    "- Include examples that demonstrate uncertainty\n"
                    "- Consider adding retrieval augmentation"
                )

        if evaluation.avg_latency_ms is not None:
            if evaluation.avg_latency_ms > 1000:
                recommendations.append(
                    "High latency detected:\n"
                    "- Consider using a smaller base model\n"
                    "- Optimize inference settings\n"
                    "- Use quantization for deployment"
                )

        if not recommendations:
            recommendations.append(
                "The model shows good overall performance. "
                "Continue monitoring in production and gather user feedback."
            )

        pdf.set_font("Helvetica", "", 11)
        for i, rec in enumerate(recommendations, 1):
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(0, 8, f"Recommendation {i}:", ln=True)
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(0, 6, rec)
            pdf.ln(5)

    def get_report(self, evaluation_id: UUID) -> Optional[bytes]:
        """
        Get a generated report as bytes.

        Args:
            evaluation_id: Evaluation ID

        Returns:
            PDF bytes or None if not found
        """
        report_pattern = f"evaluation_{evaluation_id}_*.pdf"
        reports = list(self.storage_path.glob(report_pattern))

        if reports:
            # Get most recent
            latest = max(reports, key=lambda p: p.stat().st_mtime)
            return latest.read_bytes()

        return None


# Global reporter instance
evaluation_reporter = EvaluationReporter()
