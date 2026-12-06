# cli_orchestrator.py
import os
import asyncio
import argparse
from repo_crawler import RepositoryCrawler
from async_map_reduce import build_architecture_from_repomap
from parser_mvp import get_atomic_breakdown, generate_mermaid_chart, extract_function_source
from token_monitor import token_monitor
from usage_tracker import usage_tracker

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="🚀 Atomic Orchestrator: Autonomous Multi-Language Repository Decomposition Engine"
    )
    parser.add_argument(
        "path",
        type=str,
        nargs="?",
        default=".",
        help="Path to the root directory of the codebase you want to analyze (Defaults to current directory)",
    )
    parser.add_argument(
        "--map-tokens",
        type=int,
        default=2048,
        help="Maximum token budget for the PageRank repository map (Default: 2048)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=120000,
        help="Maximum pipeline token budget (Default: 120000)",
    )
    return parser.parse_args()


async def run_pipeline():
    args = parse_arguments()
    token_monitor.reset(max_pipeline_tokens=args.max_tokens)
    try:
        target_path = os.path.abspath(args.path)

        print("\n==================================================================")
        print("🤖 Welcome to the Atomic Orchestrator Terminal Interface")
        print("==================================================================")

        # Phase 1: Initialize System Crawl
        crawler = RepositoryCrawler(target_path)
        live_codebase = crawler.scan_repository()

        if not live_codebase:
            print("[!] No compatible files discovered. Exiting.")
            return

        # Phase 2: PageRank-Ranked RepoMap + Single-Call Global Architecture Synthesis
        print("\n⚡ Running PageRank Repository Map & Architecture Synthesis...")
        global_architecture, map_bundle = await build_architecture_from_repomap(
            target_path, live_codebase, max_map_tokens=args.map_tokens
        )


        print("\n==================================================================")
        print("🌐 GLOBAL SYSTEM ARCHITECTURE SUMMARY")
        print("==================================================================")
        print(global_architecture.system_overview)

        # Display discovered hierarchical module communities
        clusters = map_bundle.get("module_clusters", [])
        if clusters:
            print("\n🧩 HIERARCHICAL MODULE CLUSTERS:")
            for comm in clusters:
                print(f"  • [{comm.label}] ({len(comm.member_files)} files): {comm.summary}")

        print("\n📂 DISCOVERED FILE DIRECTORY:")


        for i, module in enumerate(global_architecture.module_index, 1):
            deps = ", ".join(module.dependencies) if module.dependencies else "None"
            print(f" [{i}] {module.filename}")
            print(f"     ↳ Core Responsibility: {module.core_purpose}")
            print(f"     ↳ Dependencies: {deps}")

        # Phase 3: Interactive Deep Dive Selection
        print("\n==================================================================")
        print("🔍 DEEP INTEGRITY COMPILATION & VISUALIZATION")
        print("==================================================================")

        try:
            selection = (
                int(input("\nEnter the number [#] of the specific file you want to visually flowchart: "))
                - 1
            )
            if 0 <= selection < len(global_architecture.module_index):
                chosen_file = global_architecture.module_index[selection].filename
                raw_code = live_codebase[chosen_file]

                print(f"\nTargeting functions in: {chosen_file}")
                print(f"Available entry points: {global_architecture.module_index[selection].exported_functions}")
                target_func = input("Type the name of the function you want to decompose completely: ").strip()

                print(f"\n🎨 Executing Structural Breakdown Pipeline on {chosen_file} -> {target_func}()...")

                # Extract ONLY the target function + called helper signatures
                sliced_code = extract_function_source(
                    raw_code,
                    target_func,
                    filename=chosen_file,
                    codebase=live_codebase,
                    all_tags_by_file=map_bundle["all_tags_by_file"],
                )
                print(f"✂️  AST Slicer: Reduced payload from {len(raw_code)} chars to {len(sliced_code)} chars.")

                decomposition_result = get_atomic_breakdown(target_func, sliced_code)
                generate_mermaid_chart(decomposition_result)

                print("💡 Copy the Mermaid block above and paste it into http://mermaid.live to see your colored flowchart!")
            else:
                print("[!] Invalid index selection. Exiting CLI execution loop.")
        except ValueError:
            print("[!] Input error. Please pass an integer index.")

    finally:
        print(usage_tracker.render_cli_summary())


if __name__ == "__main__":
    if not os.environ.get("GROQ_API_KEY"):
        print("[!] ERROR: Please set your GROQ_API_KEY environment variable.")
    else:
        asyncio.run(run_pipeline())