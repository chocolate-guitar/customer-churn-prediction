# Contributing to Customer Churn Prediction

Thank you for contributing! Please follow these guidelines to ensure smooth collaboration.

## 🔒 Branch Protection

The `main` branch is **protected**. All changes must go through pull requests.

## 🚀 Workflow for Contributors

### 1. Clone the Repository

```bash
git clone https://github.com/chocolate-guitar/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create a Feature Branch

**Always create a new branch for your work:**

```bash
# Update main branch first
git checkout main
git pull origin main

# Create your feature branch
git checkout -b feature/your-feature-name
```

**Branch naming conventions:**
- `feature/add-new-model` - New features
- `bugfix/fix-prediction-error` - Bug fixes
- `enhancement/improve-ui` - Improvements
- `docs/update-readme` - Documentation

### 3. Make Your Changes

- Write clean, documented code
- Follow existing code style
- Test your changes locally
- Commit frequently with clear messages

```bash
git add .
git commit -m "Add: describe what you added"
```

**Commit message format:**
- `Add: new feature description`
- `Fix: bug description`
- `Update: what was updated`
- `Refactor: what was refactored`

### 4. Push Your Branch

```bash
git push origin feature/your-feature-name
```

### 5. Create a Pull Request

1. Go to the repository on GitHub
2. Click **"Compare & pull request"**
3. Fill in the PR template:
   - **Title**: Brief description of changes
   - **Description**: What changed and why
   - **Testing**: How you tested the changes
4. Request review from team members
5. Wait for approval before merging

### 6. After PR is Merged

```bash
# Switch back to main
git checkout main

# Pull latest changes
git pull origin main

# Delete your local feature branch
git branch -d feature/your-feature-name
```

## 🛡️ Protected Main Branch Rules

- ❌ **No direct commits** to `main`
- ✅ **All changes require pull requests**
- ✅ **At least 1 approval** required before merging
- ✅ **All tests must pass** before merging

## 📝 Code Review Guidelines

### For Reviewers:
- Review code within 24 hours
- Test the changes locally if possible
- Provide constructive feedback
- Approve only when satisfied with quality

### For Contributors:
- Address all review comments
- Update PR based on feedback
- Be respectful and professional

## 🧪 Testing Your Changes

Before pushing, test locally:

```bash
# Run the application
uvicorn api.main:app --reload

# Test in browser
# Visit http://127.0.0.1:8000
```

## 📊 Project Structure

```
├── api/           # FastAPI backend
├── src/           # ML pipeline and utilities
├── frontend/      # HTML/CSS/JS UI
├── models/        # Trained models (not in repo)
├── data/          # Dataset (not in repo)
└── requirements.txt
```

## 🐛 Reporting Issues

Found a bug? Create an issue:
1. Go to **Issues** tab
2. Click **New Issue**
3. Provide:
   - Clear title
   - Steps to reproduce
   - Expected vs actual behavior
   - Screenshots if applicable

## 💡 Feature Requests

Have an idea? We'd love to hear it:
1. Create an issue with `[Feature Request]` in the title
2. Describe the feature and its benefits
3. Discuss with the team before implementing

## 📞 Questions?

- Create a GitHub Discussion
- Tag team members in issues
- Ask in pull request comments

---

**Happy Coding! 🚀**
