import { Cohorts } from "./Cohorts";
import {
  Layers,
  FolderPlus,
  ShieldAlert,
  BookOpenText,
  Combine,
} from "lucide-react";
import type { Notify, Sample, Settings } from "./api";
import { Sources } from "./Sources";
import { Quarantine } from "./Quarantine";
import { MergePanel } from "./MergePanel";
import { TemplateStudio } from "./TemplateStudio";
import "./styles/tools.css";

const tools = [
  "数据源管理",
  "隔离审核区",
  "灾种与提示词",
  "导出与合并",
  "工作集管理",
];
const icons = [FolderPlus, ShieldAlert, BookOpenText, Combine, Layers];
export function ToolNav({
  page,
  go,
}: {
  page: number;
  go: (p: number) => void;
}) {
  return (
    <div className="toolNav">
      {tools.map((name, i) => {
        const Icon = icons[i];
        return (
          <button
            key={name}
            className={page === 4 + i ? "active" : ""}
            onClick={() => go(i + 4)}
          >
            <Icon />
            {name}
          </button>
        );
      })}
    </div>
  );
}
export type ToolProps = {
  config: Settings;
  notify: Notify;
  reload: () => void;
  editId: string;
  imported: (r: import("./SourceImport").Receipt) => void;
  reviewCohort: (id: string) => void;
  go: (p: number, s?: Sample) => void;
};
export function StudioTools({ page, ...props }: ToolProps & { page: number }) {
  return (
    <main className="tools">
      <div className="heading">
        <h1>{tools[page - 4]}</h1>
        <button onClick={() => props.go(0)}>返回样本库</button>
      </div>
      {page === 4 ? (
        <Sources {...props} />
      ) : page === 5 ? (
        <Quarantine {...props} />
      ) : page === 6 ? (
        <TemplateStudio {...props} />
      ) : page === 8 ? (
        <Cohorts {...props} />
      ) : (
        <MergePanel {...props} />
      )}
    </main>
  );
}
