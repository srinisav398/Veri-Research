"""
CLI Execution Script for Demonstration and Batch Testing
"""
import sys
from pipeline import VeriResearchPipeline
from tabulate import tabulate
from rich.console import Console
from rich.panel import Panel

console = Console()

def main():
    if len(sys.argv) > 1:
        topic = " ".join(sys.argv[1:])
    else:
        topic = "State of Solid-State Electrolytes in Lithium Metal Batteries"

    console.print(Panel(f"[bold green]Starting VeriResearch Multi-Agent Engine[/bold green]\nTopic: {topic}"))
    
    pipeline = VeriResearchPipeline()
    report = pipeline.run(topic)

    console.print("\n[bold cyan]========== FINAL VERIFIED RESEARCH REPORT ==========[/bold cyan]\n")
    for sec in report.sections:
        console.print(f"## {sec.section_title}\n")
        console.print(sec.verified_markdown)
        console.print("\n" + "-"*60 + "\n")

    # Output Verification Audit Table
    console.print("[bold yellow]Claim-Level Audit Trail Table:[/bold yellow]\n")
    table_data = []
    for sec in report.sections:
        for v in sec.verifications:
            table_data.append([
                sec.section_title[:15],
                v.claim_text[:40] + "...",
                v.status,
                f"{v.confidence:.2f}",
                v.matched_source[:20] if v.matched_source else "N/A"
            ])

    print(tabulate(table_data, headers=["Section", "Atomic Claim", "Status", "Confidence", "Evidence Source"], tablefmt="grid"))
    
    # Summary Metrics
    console.print(f"\n[bold green]Report Verification Summary:[/bold green]")
    console.print(f"- Total Claims Decomposed: {report.total_claims}")
    console.print(f"- Grounded / Verified: {report.grounded_claims}")
    console.print(f"- Refuted / Repaired: {report.refuted_claims}")
    console.print(f"- Ungrounded: {report.ungrounded_claims}")
    precision = (report.grounded_claims / report.total_claims) * 100 if report.total_claims else 0
    console.print(f"- [bold]Final Grounded Precision: {precision:.1f}%[/bold]")

if __name__ == "__main__":
    main()