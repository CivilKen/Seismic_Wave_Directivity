# 貢獻與版本控管規則

這份文件說明這個 repo 的分支、commit、PR 與版本號規則。

> 本 repo 的預設分支目前叫 `master`，下文的 `main` 指的就是它；改名要另外決定。

## 分支

- `main` 隨時保持可以執行，不直接在上面改。
- 每個修改開一個短期分支，合併後刪除。

| 前綴 | 用途 | 例子 |
|---|---|---|
| `feat/` | 新功能 | `feat/save-system` |
| `fix/` | 修 bug | `fix/login-crash` |
| `refactor/` | 整理程式，不改行為 | `refactor/split-parser` |
| `docs/` | 文件 | `docs/update-readme` |

需要長期並存的另一個版本，用固定名稱的分支（例如 `variant/名稱`），在 README 說明它和 `main` 的差別，並定期把 `main` 的修正合併過去。

## Commit

格式採用 [Conventional Commits](https://www.conventionalcommits.org/)：

```text
類型(範圍): 做了什麼

為什麼要改（需要時才寫）
```

- 類型：`feat`、`fix`、`refactor`、`perf`、`docs`、`test`、`build`、`ci`、`chore`
- 範圍可以省略。說明用中文或英文都可以，但全專案統一。
- 一個 commit 只做一件事，而且當下的程式要能執行。
- 純排版的修改自成一個 commit，不和功能修改混在一起。

```text
好：fix(save): 修正讀檔時回合數歸零的問題
好：feat: 新增匯出 CSV 功能
不好：update
```

## Pull Request

即使只有一個人開發也走 PR，每次改動都有說明和完整 diff 可以查。PR 內容照 `.github/pull_request_template.md` 填寫。

合併方式統一用 squash merge，讓 `main` 上一個 PR 對應一個 commit。例外是長期並存的分支之間同步，要用一般的 merge。

## 版本號

採用[語意化版本](https://semver.org/lang/zh-TW/) `主版本.次版本.修訂號`：

| 情況 | 變化 |
|---|---|
| 修 bug，用法不變 | `1.2.3` → `1.2.4` |
| 加功能，舊用法仍可用 | `1.2.3` → `1.3.0` |
| 舊用法、存檔或設定不再相容 | `1.2.3` → `2.0.0` |

- 還在開發初期從 `0.1.0` 開始，介面穩定後再發 `1.0.0`。
- 程式裡的版本號只在一個地方定義，並和 git tag 一致。
- 不用 `v2_final`、`新版` 這類檔名或資料夾來區分版本。
- 已經發佈的 tag 不移動、不重用；有問題就發下一個修訂版。

## 發佈新版本

1. 開一個 PR，更新版本號，並把 `CHANGELOG.md` 的 Unreleased 內容移到新版本底下。
2. 合併後打 tag 並建立 Release：

```bash
git switch main
git pull --ff-only
git tag -a v0.2.0 -m "v0.2.0"
git push origin v0.2.0
gh release create v0.2.0 --verify-tag --title "v0.2.0" --notes "貼上 CHANGELOG 這一版的內容"
```

## 退回修改

已經 push 的修改用 `git revert` 退回，不用 `git reset` 加 force push。

## 機密與個人資料

- API key、密碼、token 一律用環境變數讀取，repo 裡只放沒有真值的 `.env.example`。
- commit 前用 `git diff --cached` 確認沒有機密、個人資料或超過 50 MiB 的檔案。
