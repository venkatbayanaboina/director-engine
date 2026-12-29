/** Keeps a crash in one area (e.g. the 3D view) from blanking the whole app. */
import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props {
  title: string;
  children: ReactNode;
  /** Changing this key resets the boundary (e.g. when another scene opens). */
  resetKey?: string;
}

interface State {
  error: Error | null;
  attempt: number;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null, attempt: 0 };

  static getDerivedStateFromError(error: Error): Partial<State> {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(`[${this.props.title}]`, error, info.componentStack);
  }

  componentDidUpdate(prev: Props): void {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }

  retry = (): void => {
    this.setState((s) => ({ error: null, attempt: s.attempt + 1 }));
  };

  render(): ReactNode {
    if (this.state.error) {
      return (
        <div className="crash" role="alert">
          <b>{this.props.title} crashed</b>
          <span className="muted small">{this.state.error.message}</span>
          <span className="muted small">Your scene is safe on the server. Reload the view; if it keeps failing, reload the page.</span>
          <button className="btn small" onClick={this.retry}>
            Reload view
          </button>
        </div>
      );
    }
    // a fresh key per attempt remounts the subtree (new WebGL context etc.)
    return <div key={this.state.attempt} className="boundary">{this.props.children}</div>;
  }
}
