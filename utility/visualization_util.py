import matplotlib.pyplot as plt


def plot_data(series, title, xlabel, ylabel, legend, save_path=None, show=False):
    fig, ax = plt.subplots()
    ax.plot(series)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if legend:
        ax.legend(legend if isinstance(legend, (list, tuple)) else [legend])
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig, ax


def plot_data_many(series_list, title, xlabel, ylabel, legend, save_path=None, show=False):
    fig, ax = plt.subplots()
    for series in series_list:
        ax.plot(series)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if legend:
        ax.legend(legend)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()
    return fig, ax
