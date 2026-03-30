from vllm.logger import init_logger

from omni_npu.connector.ec_connector.shared_memory_connector import ECSharedMemoryConnector

logger = init_logger(__name__)


def register_ec_connectors() -> None:
    from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
    
    connector_name = ECSharedMemoryConnector.__name__
    
    # Check if already registered to avoid ValueError
    if connector_name in ECConnectorFactory._registry:
        logger.debug(f"Connector '{connector_name}' is already registered, skipping")
        return
    
    logger.info("connector: starting EC connector registration")
    ECConnectorFactory.register_connector(
        connector_name,
        ECSharedMemoryConnector.__module__,
        ECSharedMemoryConnector.__name__,
    )
    logger.info("connector: EC connector registration finished")
