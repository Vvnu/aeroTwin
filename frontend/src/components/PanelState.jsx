// Shared loading and error box for the panels that read from the backend.
export default function PanelState({ status, error, onRetry }) {
  if (status === 'error') {
    return (
      <div className="panel-state panel-state-error" role="alert">
        <p>{error}</p>
        {onRetry && (
          <button type="button" onClick={onRetry}>
            Try again
          </button>
        )}
      </div>
    )
  }
  return <div className="panel-state">Loading...</div>
}
