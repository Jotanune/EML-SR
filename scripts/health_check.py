#!/usr/bin/env python3
import os
import sys
import subprocess
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def check_task_list():
    """Count incomplete tasks in task.md or equivalent."""
    task_file = os.path.join(BASE_DIR, 'task.md')
    if not os.path.exists(task_file):
        # Check templates for demo purposes
        task_file = os.path.join(BASE_DIR, 'templates', 'task.md')
        if not os.path.exists(task_file):
            return 0, 0

    incomplete = 0
    complete = 0
    try:
        with open(task_file, 'r', encoding='utf-8') as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith("- [x]") or stripped.startswith("- [X]"):
                    complete += 1
                elif stripped.startswith("- [ ]"):
                    incomplete += 1
    except Exception as e:
        print(f"[WARN] Could not read task.md: {e}")

    return incomplete, complete

def check_outdated_dependencies():
    """Runs npm outdated or returns status if package.json exists."""
    pkg_json = os.path.join(BASE_DIR, 'package.json')
    if not os.path.exists(pkg_json):
        return "No package.json found. Skipping package check."

    try:
        result = subprocess.run(
            ['npm', 'outdated', '--json'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        if result.stdout.strip():
            outdated = json.loads(result.stdout)
            return f"[WARN] {len(outdated)} outdated npm packages found."
        return "[OK] All npm packages up to date."
    except Exception:
        return "[WARN] npm not installed or failed to check outdated dependencies."

def check_undocumented_files():
    """Count source files that do not contain standard documentation markers."""
    src_dir = os.path.join(BASE_DIR, 'src')
    if not os.path.exists(src_dir):
        return 0, 0

    undocumented = 0
    total = 0
    for root, _, files in os.walk(src_dir):
        for file in files:
            if file.endswith(('.ts', '.js', '.jsx', '.tsx', '.py', '.svelte')):
                total += 1
                filepath = os.path.join(root, file)
                try:
                    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                        content = f.read()
                        if not ('/**' in content or '/*' in content or '://' in content or '"""' in content or '#' in content):
                            undocumented += 1
                except Exception:
                    pass
    return undocumented, total

def check_skills():
    """Scans and validates skills inside .github/skills/"""
    skills_dir = os.path.join(BASE_DIR, '.github', 'skills')
    if not os.path.exists(skills_dir):
        return 0, 0, []

    errors = 0
    total = 0
    issues = []

    try:
        subdirs = sorted([d for d in os.listdir(skills_dir) if os.path.isdir(os.path.join(skills_dir, d))])
    except Exception:
        return 0, 0, []

    for subdir in subdirs:
        total += 1
        skill_file = os.path.join(skills_dir, subdir, 'SKILL.md')
        if not os.path.exists(skill_file):
            errors += 1
            issues.append(f"Missing SKILL.md in folder: {subdir}")
            continue

        try:
            with open(skill_file, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            frontmatter = {}
            if content.startswith("---"):
                parts = content.split("---", 2)
                if len(parts) >= 3:
                    yaml_text = parts[1]
                    for line in yaml_text.splitlines():
                        if ":" in line:
                            key, val = line.split(":", 1)
                            frontmatter[key.strip().lower()] = val.strip().strip('"').strip("'")

            if not frontmatter:
                errors += 1
                issues.append(f"Invalid YAML delimiters in: {subdir}/SKILL.md")
                continue

            if 'name' not in frontmatter or not frontmatter['name']:
                errors += 1
                issues.append(f"Missing 'name' field in: {subdir}/SKILL.md")
            if 'description' not in frontmatter or not frontmatter['description']:
                errors += 1
                issues.append(f"Missing 'description' field in: {subdir}/SKILL.md")
        except Exception as e:
            errors += 1
            issues.append(f"Error parsing {subdir}/SKILL.md: {e}")

    return total, errors, issues

def main():
    print("[HEALTH] Starting Project Health Check...")
    print("====================================")

    # 1. Check tasks
    inc, comp = check_task_list()
    total_tasks = inc + comp
    if total_tasks > 0:
        completion_pct = (comp / total_tasks) * 100
        print(f"[TASKS] Tasks Checklist: {comp}/{total_tasks} completed ({completion_pct:.1f}%)")
        print(f"   ({inc} remaining tasks to resolve)")
    else:
        print("[TASKS] Tasks Checklist: No active tasks file found.")

    # 2. Check documentation
    undoc, total_files = check_undocumented_files()
    if total_files > 0:
        doc_pct = ((total_files - undoc) / total_files) * 100
        print(f"[DOCS] Code Documentation: {total_files - undoc}/{total_files} files documented ({doc_pct:.1f}%)")
        if undoc > 0:
            print(f"   [WARN] {undoc} files missing docstrings or block comments.")
    else:
        print("[DOCS] Code Documentation: No files in /src folder to check.")

    # 3. Check active behavior skills
    tot_skills, skill_errs, skill_issues = check_skills()
    if tot_skills > 0:
        if skill_errs == 0:
            print(f"[SKILLS] Active Behavior Skills: {tot_skills} loaded and validated successfully.")
        else:
            print(f"[SKILLS] Active Behavior Skills: {tot_skills} loaded ({skill_errs} errors found).")
            for issue in skill_issues:
                print(f"   [WARN] {issue}")
    else:
        print("[SKILLS] Active Behavior Skills: No skills found.")

    # 4. Check packages
    package_status = check_outdated_dependencies()
    print(f"[DEPS] Dependencies status: {package_status}")

    print("====================================")
    print("[HEALTH] Health Check Finished.")
    return 0

if __name__ == '__main__':
    sys.exit(main())
