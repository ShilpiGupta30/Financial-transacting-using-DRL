
#pragma once

#include <vector>
#include <stdexcept>

enum class BurstType {
    CPU,
    DISK_IO
};

enum class RuntimeState {
    NEW,
    CPU_READY,
    CPU_RUNNING,
    IO_QUEUED,
    IO_RUNNING,
    COMPLETED,
    FAILED
};

struct WorkBurst {
    BurstType type;
    int duration;
};

class TransactionRuntime {
public:
    TransactionRuntime(int transactionID,
                       const std::vector<WorkBurst>& bursts);

    int getTransactionID() const;
    RuntimeState getState() const;
    BurstType getCurrentBurstType() const;
    int getRemainingBurstTime() const;
    bool isCompleted() const;

    void admit();
    void dispatchCPU();
    void executeCPU(int units);

    void startDiskIO();
    void executeDiskIO(int units);

    void abort();

private:
    int transactionID;
    std::vector<WorkBurst> bursts;
    std::size_t currentBurstIndex;
    int remainingBurstTime;
    RuntimeState state;

    void advanceBurst();
    void validateBursts() const;
};